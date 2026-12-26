// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Tom Laumen - ARI.engineer

//! 1D-zettingsmodel: Darcy-bergingsvergelijking (als D-Settlement) + Hansbo-drains + NEN-Bjerrum,
//! met onderwaterzakken van de ophoging. Volledig impliciet, O(N) per iteratie,
//! tweede orde in de tijd.
//!
//! Eenheden: m, dag, kPa. Druk en samendrukking zijn positief, z is omlaag.
//! Rekken zijn lineair (t.o.v. de begindikte).
const std = @import("std");

// ---------------------------------------------------------------- C-interface
// De volgorde van de velden moet gelijk zijn aan _Input en _Output in _core.py.

pub const Invoer = extern struct {
    // Grid: n cellen, van boven naar beneden
    n: usize,
    h: [*]const f64, // celdikte [m]
    sigma0: [*]const f64, // verticale korrelspanning op t=0 [kPa]
    sigma_p: [*]const f64, // grensspanning [kPa]
    rr: [*]const f64, // RR, herbelasten en ontlasten [-]
    cr: [*]const f64, // CR, maagdelijk [-]
    ca: [*]const f64, // Cα, kruip [-]
    t0: [*]const f64, // referentietijd [dag]
    kv: [*]const f64, // verticale doorlatendheid bij ε = 0 [m/dag]
    verlies: [*]const f64, // γnat - (γsat - γw): gewichtsverlies onder water [kN/m³]
    gedraineerd: [*]const f64, // 1 = u is altijd 0 in deze cel, 0 = normaal
    drain: [*]const f64, // 8 kh / (γw De² μ) [1/(kPa dag)], 0 = geen drain
    t_drain: f64, // installatietijdstip drains [dag]
    top_open: i32,
    onder_open: i32,
    // Belasting: tabel in de tijd, stuksgewijs lineair; dubbele tijd = sprong of knik
    n_b: usize,
    b_t: [*]const f64, // tijdstippen [dag]
    n_slag: usize, // slagen boven deze verticaal, van onder naar boven
    b_dikte: [*]const f64, // [n_b × n_slag] dikte per slag [m]
    slag_verlies: [*]const f64, // [n_slag] γnat - (γsat - γw) van de slag [kN/m³]
    b_q: [*]const f64, // [n_b × n] belasting per cel, na spreiding [kPa]
    b_aandeel: [*]const f64, // [n_b × n] deel van het gewichtsverlies dat deze cel voelt, na spreiding [-]
    h_droog: f64, // maaiveld boven water op t=0 [m], negatief = onder water
    onderwaterzakken: i32,
    // Uitvoertijdstippen (oplopend) en rekeninstellingen
    n_uit: usize,
    t_uit: [*]const f64,
    gamma_w: f64,
    dt_begin: f64,
    tol: f64,
    max_stappen: usize,
};

pub const Uitvoer = extern struct {
    zetting: [*]f64, // [n_uit]
    belasting: [*]f64, // [n_uit]
    u: [*]f64, // [n_uit × n]
    rek: [*]f64, // [n_uit × n]
    sigma: [*]f64, // [n_uit × n]
    stappen: usize,
    iteraties: usize,
    verworpen: usize,
    fout_t: f64, // tijdstip en cel bij status geen_korrelspanning
    fout_cel: usize,
};

const Status = enum(i32) { ok = 0, geen_geheugen = 1, geen_convergentie = 2, te_veel_stappen = 3, geen_korrelspanning = 4 };

export fn asettlement_bereken(in: *const Invoer, uit: *Uitvoer) callconv(.c) i32 {
    const status = bereken(in, uit) catch Status.geen_geheugen;
    return @intFromEnum(status);
}

// ---------------------------------------------------------------- NEN-Bjerrum

const Rek = struct { eps: f64, d_sigma: f64 };

/// Rek aan het eind van een tijdstap, en de afgeleide naar σ'.
///
///   ε     = RR · log(σ'/σ'0) + kruip
///   kruip : dε/dt = Cα/(ln10 · t0) · 10^[-(ε - ε_ref)/Cα]
///   ε_ref = RR · log(σp/σ'0) + CR · log(σ'/σp)      de isotache van t0 (1 dag)
///
/// Eerst de elastische sprong langs de RR-lijn, daarna kruip bij de σ' van het
/// einde van de stap. Dat tweede deel heeft een gesloten oplossing (de
/// equivalente leeftijd), dus een lokale Newton-iteratie is niet nodig.
fn nenBjerrum(in: *const Invoer, i: usize, sigma: f64, sigma_oud: f64, eps_oud: f64, dt: f64) Rek {
    // Per ln in plaats van per log10, want @log en @exp zijn sneller
    const rr = in.rr[i] / std.math.ln10;
    const cr = in.cr[i] / std.math.ln10;
    const ca = in.ca[i] / std.math.ln10;

    const eps_el = eps_oud + rr * @log(sigma / sigma_oud);
    const eps_ref = rr * @log(in.sigma_p[i] / in.sigma0[i]) + cr * @log(sigma / in.sigma_p[i]);

    // x = dt / (equivalente leeftijd), via de logaritme tegen overflow
    const ln_x = @log(dt / in.t0[i]) + (eps_ref - eps_el) / ca;
    var kruip: f64 = ca * ln_x;
    var w: f64 = 1.0;
    if (ln_x < 35.0) {
        const x = @exp(ln_x);
        kruip = ca * std.math.log1p(x);
        w = x / (1.0 + x);
    }
    return .{
        .eps = eps_el + kruip,
        // w = 0: elastisch (RR), w = 1: maagdelijk (CR)
        .d_sigma = (rr + w * (cr - rr)) / sigma,
    };
}

// ----------------------------------------------------------------- Belasting

const Tijdstip = struct {
    a: usize, // rij ervoor en erna in de belastingtabel
    b: usize,
    f: f64,

    /// Op een sprong geldt de rij vóór de sprong.
    fn zoek(in: *const Invoer, t: f64) Tijdstip {
        if (t <= in.b_t[0]) return .{ .a = 0, .b = 0, .f = 0 };
        for (1..in.n_b) |i| {
            if (in.b_t[i] >= t) {
                const f = (t - in.b_t[i - 1]) / (in.b_t[i] - in.b_t[i - 1]);
                return .{ .a = i - 1, .b = i, .f = f };
            }
        }
        return .{ .a = in.n_b - 1, .b = in.n_b - 1, .f = 0 };
    }

    /// Waarde van cel i in een tabel met `kolommen` waarden per tijdstip.
    fn lees(k: Tijdstip, w: [*]const f64, kolommen: usize, i: usize) f64 {
        const wa = w[k.a * kolommen + i];
        return wa + k.f * (w[k.b * kolommen + i] - wa);
    }
};

/// Belasting per cel (w.q) en de afgeleide naar de zetting (w.dq).
///
/// Wat onder de grondwaterstand zakt weegt nog (γsat - γw) in plaats van γ:
///   1. eerst de droge toplaag: het deel tussen (h_droog - c) en h_droog, met c de
///      zetting op grondwaterniveau. Dit telt alleen voor cellen eronder;
///   2. dan de ophoging, zodra het maaiveld zelf onder water komt.
/// `s` is de zetting van het maaiveld, `korst` de samendrukking boven water.
fn belasting(in: *const Invoer, w: Werk, t: f64, s: f64, korst: f64) void {
    const k = Tijdstip.zoek(in, t);
    const zakt = in.onderwaterzakken != 0;

    // Ophoging: de onderste d meter ligt onder water, de onderste slag het eerst
    const d = if (zakt) @max(0, s - in.h_droog) else 0;
    var op_kwijt: f64 = 0; // gewichtsverlies van de ophoging
    var op_dkwijt: f64 = 0; // en de afgeleide naar s: het verlies van de slag op de waterlijn
    if (d > 0) {
        var voet: f64 = 0;
        for (0..in.n_slag) |j| {
            const dikte = k.lees(in.b_dikte, in.n_slag, j);
            op_kwijt += in.slag_verlies[j] * std.math.clamp(d - voet, 0, dikte);
            if (d >= voet and d < voet + dikte) op_dkwijt = in.slag_verlies[j];
            voet += dikte;
        }
    }

    const dikte = @max(in.h_droog, 0); // droge toplaag op t=0
    const c = if (zakt) std.math.clamp(s - korst, 0, dikte) else 0;
    const grens = dikte - c; // grond tussen grens en h_droog ligt nu onder water

    var boven: f64 = 0; // bovenkant cel
    var kwijt: f64 = 0; // gewichtsverlies boven deze cel
    var dkwijt: f64 = 0; // en de afgeleide naar c
    for (0..in.n) |i| {
        const midden = boven + 0.5 * in.h[i];
        const onder = boven + in.h[i];
        const v = in.verlies[i];
        const raakt = c > 0 and c < dikte and grens >= boven and grens < onder;
        const aandeel = k.lees(in.b_aandeel, in.n, i);
        w.q[i] = k.lees(in.b_q, in.n, i) - aandeel * op_kwijt - kwijt - v * @max(0, @min(midden, dikte) - @max(boven, grens));
        w.dq[i] = -aandeel * op_dkwijt - dkwijt - (if (raakt and grens < midden) v else 0);
        kwijt += v * @max(0, @min(onder, dikte) - @max(boven, grens));
        if (raakt) dkwijt = v;
        boven = onder;
    }
}

/// Samendrukking van de grond die op t=0 boven water ligt.
fn korstZetting(in: *const Invoer, eps: []const f64) f64 {
    var som: f64 = 0;
    var boven: f64 = 0;
    for (0..in.n) |i| {
        if (boven >= in.h_droog) break;
        som += eps[i] * @min(in.h[i], in.h_droog - boven);
        boven += in.h[i];
    }
    return som;
}

// ------------------------------------------------------------- Lineaire algebra

/// Thomas-algoritme voor een symmetrische tridiagonale matrix met twee
/// rechterleden. `naast[i]` koppelt cel i-1 en i. Overschrijft diag, b1 en b2.
fn tridiagonaal2(diag: []f64, naast: []const f64, b1: []f64, b2: []f64) void {
    const n = diag.len;
    for (1..n) |i| {
        const m = naast[i] / diag[i - 1];
        diag[i] -= m * naast[i];
        b1[i] -= m * b1[i - 1];
        b2[i] -= m * b2[i - 1];
    }
    b1[n - 1] /= diag[n - 1];
    b2[n - 1] /= diag[n - 1];
    var i = n - 1;
    while (i > 0) {
        i -= 1;
        b1[i] = (b1[i] - naast[i + 1] * b1[i + 1]) / diag[i];
        b2[i] = (b2[i] - naast[i + 1] * b2[i + 1]) / diag[i];
    }
}

// ------------------------------------------------------------ Doorlatendheid

/// k = k0 · 10^(-ε/CR), met ε aan het begin van de stap. Zo blijft cv constant
/// voorbij de grensspanning. Daardoor blijft het
/// stelsel lineair in u. Tussen celmiddens geldt het harmonisch gemiddelde.
fn doorlatendheid(in: *const Invoer, w: Werk, eps: []const f64) void {
    const n = in.n;
    for (0..n) |i| w.k_factor[i] = std.math.pow(f64, 10, -eps[i] / in.cr[i]);
    for (1..n) |i| {
        const boven = in.h[i - 1] / (in.kv[i - 1] * w.k_factor[i - 1]);
        const onder = in.h[i] / (in.kv[i] * w.k_factor[i]);
        w.geleiding[i] = 2.0 / (in.gamma_w * (boven + onder));
    }
    w.geleiding[0] = if (in.top_open != 0) 2.0 * in.kv[0] * w.k_factor[0] / (in.gamma_w * in.h[0]) else 0;
    w.geleiding[n] = if (in.onder_open != 0) 2.0 * in.kv[n - 1] * w.k_factor[n - 1] / (in.gamma_w * in.h[n - 1]) else 0;
}

// ----------------------------------------------------------------- Tijdstap

const Veld = struct { u: []f64, eps: []f64, sigma: []f64, s: f64 = 0, korst: f64 = 0 };

fn nieuwVeld(mem: std.mem.Allocator, n: usize) !Veld {
    return .{ .u = try mem.alloc(f64, n), .eps = try mem.alloc(f64, n), .sigma = try mem.alloc(f64, n) };
}

const Werk = struct {
    gok: []f64, // startschatting voor σ'
    q: []f64, // belasting per cel
    dq: []f64, // dq/ds
    k_factor: []f64, // k/k0
    geleiding: []f64, // [n+1] verticale geleiding tussen cellen
    stijf: []f64, // h · dε/dσ'
    diag: []f64,
    naast: []f64,
    x1: []f64,
    x2: []f64,
};

/// Eén impliciete Euler-stap met Newton. Geeft het aantal iteraties, of null.
///
/// Onbekenden: u per cel en de totale zetting s. Vergelijkingen:
///   F_i = h_i (ε_i - ε_i,oud) - dt · uitstroom_i(u) = 0
///   G   = s - Σ h_i ε_i = 0
/// s koppelt via de belasting aan alle cellen. Met een Schur-complement blijft
/// de matrix tridiagonaal; dat kost alleen een tweede rechterlid.
///
/// Newton start bij de korrelspanning `gok` en zetting `gok_s`. Schatten in σ'
/// in plaats van u houdt σ' positief, ook als de belasting net veranderd is.
fn stap(in: *const Invoer, w: Werk, oud: Veld, nieuw: *Veld, t: f64, dt: f64, gok: []const f64, gok_s: f64) ?usize {
    const n = in.n;
    const drains_aan = t > in.t_drain;

    doorlatendheid(in, w, oud.eps);

    nieuw.s = gok_s;
    nieuw.korst = oud.korst;
    belasting(in, w, t, nieuw.s, nieuw.korst);
    for (0..n) |i| {
        nieuw.u[i] = if (in.gedraineerd[i] != 0) 0 else in.sigma0[i] + w.q[i] - gok[i];
    }

    for (1..41) |iteratie| {
        var som_adq: f64 = 0;
        var som_eps: f64 = 0;

        for (0..n) |i| {
            const sigma = in.sigma0[i] + w.q[i] - nieuw.u[i];
            if (sigma <= 0) return null;
            const rek = nenBjerrum(in, i, sigma, oud.sigma[i], oud.eps[i], dt);
            nieuw.sigma[i] = sigma;
            nieuw.eps[i] = rek.eps;

            const a = in.h[i] * rek.d_sigma;
            w.stijf[i] = a;
            som_adq += a * w.dq[i];
            som_eps += in.h[i] * rek.eps;

            if (in.gedraineerd[i] != 0) { // u ligt vast: de vergelijking wordt du = 0
                w.diag[i] = 1;
                w.naast[i] = 0;
                w.x1[i] = 0;
                w.x2[i] = 0;
                continue;
            }

            const g_drain = if (drains_aan) in.drain[i] * w.k_factor[i] * in.h[i] else 0;
            const boven = w.geleiding[i];
            const onder = w.geleiding[i + 1];
            const u_boven = if (i > 0) nieuw.u[i - 1] else 0;
            const u_onder = if (i + 1 < n) nieuw.u[i + 1] else 0;
            const uitstroom = boven * (nieuw.u[i] - u_boven) +
                onder * (nieuw.u[i] - u_onder) + g_drain * nieuw.u[i];

            w.diag[i] = a + dt * (boven + onder + g_drain);
            w.naast[i] = if (i > 0 and in.gedraineerd[i - 1] != 0) 0 else -dt * boven;
            w.x1[i] = in.h[i] * (rek.eps - oud.eps[i]) - dt * uitstroom;
            w.x2[i] = a * w.dq[i];
        }

        tridiagonaal2(w.diag, w.naast, w.x1, w.x2);

        // Schur-complement voor de zettingscorrectie ds
        var a_x1: f64 = 0;
        var a_x2: f64 = 0;
        for (0..n) |i| {
            a_x1 += w.stijf[i] * w.x1[i];
            a_x2 += w.stijf[i] * w.x2[i];
        }
        const ds = (som_eps - nieuw.s - a_x1) / (1.0 - som_adq + a_x2);

        // Demping: σ' mag per iteratie hoogstens 80% afnemen
        var demping: f64 = 1;
        var correctie: f64 = 0;
        for (0..n) |i| {
            w.x1[i] += ds * w.x2[i]; // nu du
            const d_sigma = w.dq[i] * ds - w.x1[i];
            correctie = @max(correctie, @abs(d_sigma) / nieuw.sigma[i]);
            if (d_sigma < 0) demping = @min(demping, -0.8 * nieuw.sigma[i] / d_sigma);
        }
        if (!std.math.isFinite(correctie)) return null;

        // Newton convergeert kwadratisch: na een correctie van 1e-5 is de fout
        // ongeveer 1e-10. Werk alles lineair bij in plaats van opnieuw te rekenen.
        if (correctie < 1e-5 and @abs(ds) < 1e-5) {
            for (0..n) |i| {
                const d_sigma = w.dq[i] * ds - w.x1[i];
                nieuw.u[i] += w.x1[i];
                nieuw.sigma[i] += d_sigma;
                nieuw.eps[i] += w.stijf[i] / in.h[i] * d_sigma;
            }
            nieuw.s += ds;
            nieuw.korst = korstZetting(in, nieuw.eps);
            return iteratie;
        }

        // De korst volgt de laatste rek; dat scheelt een extra rij in de matrix.
        // Werk σ' bij en leid u daaruit af. Zo blijft σ' positief, ook als de
        // ophoging net het water raakt en de belasting ineens anders verloopt.
        nieuw.s += demping * ds;
        nieuw.korst = korstZetting(in, nieuw.eps);
        for (0..n) |i| nieuw.sigma[i] += demping * (w.dq[i] * ds - w.x1[i]);
        belasting(in, w, t, nieuw.s, nieuw.korst);
        for (0..n) |i| {
            if (in.gedraineerd[i] != 0) continue; // u blijft 0
            nieuw.u[i] = in.sigma0[i] + w.q[i] - nieuw.sigma[i];
        }
    }
    return null;
}

/// Richardson-extrapolatie: één hele stap (grof) tegenover twee halve (fijn).
/// 2·fijn - grof is tweede orde en blijft L-stabiel; |fijn - grof| is de
/// foutschatting. Geeft de fout relatief aan de tolerantie, of null.
fn dubbeleStap(in: *const Invoer, uit: *Uitvoer, w: Werk, oud: Veld, grof: *Veld, half: *Veld, nieuw: *Veld, t: f64, t_nieuw: f64) ?f64 {
    const dt = t_nieuw - t;
    const t_half = t + 0.5 * dt;

    // Hele stap: ongedraineerde gok, σ' en s veranderen nog niet
    uit.iteraties += stap(in, w, oud, grof, t_nieuw, dt, oud.sigma, oud.s) orelse return null;

    // Halve stappen: de hele stap is al bekend en wijst de weg
    for (w.gok, oud.sigma, grof.sigma) |*g, x, y| g.* = 0.5 * (x + y);
    uit.iteraties += stap(in, w, oud, half, t_half, t_half - t, w.gok, 0.5 * (oud.s + grof.s)) orelse return null;
    uit.iteraties += stap(in, w, half.*, nieuw, t_nieuw, t_nieuw - t_half, grof.sigma, grof.s) orelse return null;

    const fout_s = @abs(nieuw.s - grof.s);
    nieuw.s = 2 * nieuw.s - grof.s;
    nieuw.korst = 2 * nieuw.korst - grof.korst;
    belasting(in, w, t_nieuw, nieuw.s, nieuw.korst);
    const q = w.q[in.n - 1];

    // Fout in u: kwadratisch gemiddelde over de diepte. De slechtste cel is te
    // streng: dat is na een belastingstap een dun randcelletje.
    var som_du2: f64 = 0;
    var dikte: f64 = 0;
    for (0..in.n) |i| {
        const du = nieuw.u[i] - grof.u[i];
        som_du2 += in.h[i] * du * du;
        dikte += in.h[i];
        nieuw.u[i] = 2 * nieuw.u[i] - grof.u[i];
        nieuw.eps[i] = 2 * nieuw.eps[i] - grof.eps[i];
        nieuw.sigma[i] = in.sigma0[i] + w.q[i] - nieuw.u[i];
        if (nieuw.sigma[i] <= 0) return null;
    }
    const fout_u = @sqrt(som_du2 / dikte);
    return @max(fout_u / (in.tol * @max(10.0, @abs(q))), fout_s / (in.tol * (0.01 + @abs(nieuw.s))));
}

// ------------------------------------------------------------------ Tijdlus

/// Grens voor σ'/σ'0 waaronder een cel geen korrelspanning meer heeft.
const min_korrelspanning = 1e-3;

/// Eerstvolgende sprong in de belasting. Een sprong staat dubbel in de tabel (ervoor en erna); een enkele rij is een
/// tussenpunt van een geleidelijk verloop, en daar hoeft de tijdstap niet opnieuw klein te beginnen.
fn volgendeTijd(t: f64, n: usize, ts: [*]const f64) f64 {
    for (1..n) |i| {
        if (ts[i - 1] > t and ts[i] == ts[i - 1]) return ts[i];
    }
    return std.math.inf(f64);
}

fn schrijf(in: *const Invoer, uit: *Uitvoer, k: usize, v: Veld, q: f64) void {
    const n = in.n;
    uit.zetting[k] = v.s;
    uit.belasting[k] = q;
    @memcpy(uit.u[k * n ..][0..n], v.u);
    @memcpy(uit.rek[k * n ..][0..n], v.eps);
    @memcpy(uit.sigma[k * n ..][0..n], v.sigma);
}

fn bereken(in: *const Invoer, uit: *Uitvoer) !Status {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    const n = in.n;

    var oud = try nieuwVeld(mem, n);
    var nieuw = try nieuwVeld(mem, n);
    var half = try nieuwVeld(mem, n);
    var grof = try nieuwVeld(mem, n);
    const w = Werk{
        .q = try mem.alloc(f64, n),
        .dq = try mem.alloc(f64, n),
        .gok = try mem.alloc(f64, n),
        .k_factor = try mem.alloc(f64, n),
        .geleiding = try mem.alloc(f64, n + 1),
        .stijf = try mem.alloc(f64, n),
        .diag = try mem.alloc(f64, n),
        .naast = try mem.alloc(f64, n),
        .x1 = try mem.alloc(f64, n),
        .x2 = try mem.alloc(f64, n),
    };

    @memset(oud.u, 0);
    @memset(oud.eps, 0);
    @memcpy(oud.sigma, in.sigma0[0..n]);

    uit.stappen = 0;
    uit.iteraties = 0;
    uit.verworpen = 0;

    var t: f64 = 0;
    var dt = in.dt_begin;
    var k: usize = 0;

    while (k < in.n_uit and in.t_uit[k] <= 0) : (k += 1) schrijf(in, uit, k, oud, 0);

    while (k < in.n_uit) {
        if (uit.stappen + uit.verworpen >= in.max_stappen) return .te_veel_stappen;

        // Eindig precies op uitvoertijden en op knikken in de belasting
        var knik = volgendeTijd(t, in.n_b, in.b_t);
        if (in.t_drain > t) knik = @min(knik, in.t_drain);
        const grens = @min(knik, in.t_uit[k]);
        const afgekapt = t + dt * 1.0001 >= grens;
        const t_nieuw = if (afgekapt) grens else t + dt;
        const dt_nu = t_nieuw - t;

        const fout = dubbeleStap(in, uit, w, oud, &grof, &half, &nieuw, t, t_nieuw) orelse {
            uit.verworpen += 1;
            dt = 0.25 * dt_nu;
            if (dt < 1e-14) return .geen_convergentie;
            continue;
        };
        const groei = std.math.clamp(0.9 / @sqrt(@max(fout, 1e-12)), 0.2, 3.0);
        if (fout > 1.5) {
            uit.verworpen += 1;
            dt = groei * dt_nu;
            continue;
        }

        uit.stappen += 1;
        // Een afgekapte stap mag de lopende stapgrootte niet verkleinen
        dt = if (afgekapt and groei >= 1) @max(dt, groei * dt_nu) else groei * dt_nu;
        t = t_nieuw;
        std.mem.swap(Veld, &oud, &nieuw);

        // De wateroverspanning draagt hier vrijwel alles: de grond barst op en er is geen evenwicht meer.
        for (oud.sigma, 0..) |sigma, i| if (sigma < min_korrelspanning * in.sigma0[i]) {
            uit.fout_t = t;
            uit.fout_cel = i;
            return .geen_korrelspanning;
        };

        if (t == knik) { // belasting of drains veranderen: opnieuw klein beginnen
            dt = in.dt_begin;
        }
        while (k < in.n_uit and in.t_uit[k] <= t) : (k += 1) {
            belasting(in, w, t, oud.s, oud.korst);
            schrijf(in, uit, k, oud, w.q[n - 1]);
        }
    }
    return .ok;
}

// ------------------------------------------------------------------- Zig-tests

test "tridiagonaal2 lost een 3x3-stelsel op" {
    var d = [_]f64{ 2, 2, 2 };
    const o = [_]f64{ 0, -1, -1 };
    var a = [_]f64{ 1, 0, 1 }; // oplossing 1, 1, 1
    var b = [_]f64{ 0, 0, 4 }; // oplossing 1, 2, 3
    tridiagonaal2(&d, &o, &a, &b);
    for (a, b, 0..) |x, y, i| {
        try std.testing.expectApproxEqAbs(1.0, x, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(i + 1)), y, 1e-12);
    }
}
