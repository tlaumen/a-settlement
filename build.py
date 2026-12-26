# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Compileert de Zig-kern (src/solver.zig).

    python build.py     in de projectmap, om te ontwikkelen
    uv build            wheel en sdist voor PyPI; roept de BuildHook hieronder aan

ASETTLEMENT_PLATFORM=<wheel-tag> uv build --wheel   bouwt voor een ander platform.
Gebruik niet `python -m build` vanuit deze map: Python pakt dan dit bestand.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# wheel-tag: (zig-target, processor, bestandsnaam)
TARGETS = {
    "manylinux_2_17_x86_64": ("x86_64-linux-gnu.2.17", "x86_64_v2", "libasettlement.so"),
    "manylinux_2_17_aarch64": ("aarch64-linux-gnu.2.17", "baseline", "libasettlement.so"),
    "musllinux_1_2_x86_64": ("x86_64-linux-musl", "x86_64_v2", "libasettlement.so"),
    "macosx_11_0_x86_64": ("x86_64-macos.11.0", "x86_64_v2", "libasettlement.dylib"),
    "macosx_11_0_arm64": ("aarch64-macos.11.0", "baseline", "libasettlement.dylib"),
    "win_amd64": ("x86_64-windows-gnu", "x86_64_v2", "asettlement.dll"),
    "win_arm64": ("aarch64-windows-gnu", "baseline", "asettlement.dll"),
}


def library_name():
    return {"win32": "asettlement.dll", "darwin": "libasettlement.dylib"}.get(sys.platform, "libasettlement.so")


def compile_library(output, target=None, cpu=None):
    """Zonder target: voor deze machine, met alles wat de processor kan."""
    output.parent.mkdir(parents=True, exist_ok=True)
    extra = ["-target", target, f"-mcpu={cpu}"] if target else []
    subprocess.run([sys.executable, "-m", "ziglang", "build-lib", "src/solver.zig", "-dynamic", "-O", "ReleaseFast",
                    "-fstrip", "--name", "asettlement", f"-femit-bin={output}", *extra], cwd=ROOT, check=True)
    return output


try:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface
except ImportError:  # gewoon `python build.py`
    pass
else:
    class BuildHook(BuildHookInterface):
        def initialize(self, version, build_data):
            tag = os.environ.get("ASETTLEMENT_PLATFORM")
            if tag:
                target, cpu, name = TARGETS[tag]
            else:
                from packaging.tags import sys_tags
                # De eerste gewone platform-tag: deze wheel is alleen voor deze machine
                tag = next(t.platform for t in sys_tags() if "linux_" not in t.platform or t.platform.startswith("linux_"))
                target, cpu, name = None, None, library_name()
            library = compile_library(ROOT / "build" / tag / name, target, cpu)
            build_data["tag"] = f"py3-none-{tag}"  # ctypes: één wheel voor alle Python-versies
            build_data["pure_python"] = False
            build_data["force_include"][str(library)] = f"asettlement/{name}"


if __name__ == "__main__":
    print("Gebouwd:", compile_library(ROOT / "asettlement" / library_name()))
