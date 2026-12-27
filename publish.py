# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Bouwt, test en publiceert het pakket vanaf deze computer. Nodig: git en uv.

    python publish.py --dry-run     alles, behalve uploaden
    python publish.py --test        naar TestPyPI
    python publish.py               naar PyPI

Het API-token komt uit UV_PUBLISH_TOKEN, ~/.pypirc of de sleutelbos; anders vraagt twine erom. Het wordt nooit getoond.
Het alternatief is de workflow release.yml, die een tag vX.Y.Z publiceert. Gebruik per versie maar één van de twee.
"""
import argparse
import configparser
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from build import ROOT, TARGETS

DIST = ROOT / "dist"


def run(*command, cwd=ROOT, **env):
    subprocess.run([str(c) for c in command], cwd=cwd, env={**os.environ, **env}, check=True)


def python_in(venv):
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def check_source():
    version = re.search(r'^__version__ = "(.+)"$', (ROOT / "asettlement/__init__.py").read_text("utf-8"), re.M)[1]
    if f"## {version}" not in (ROOT / "CHANGELOG.md").read_text("utf-8"):
        sys.exit(f"CHANGELOG.md heeft geen kop voor versie {version}")
    changes = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if changes:
        sys.exit(f"Er zijn wijzigingen die nog niet zijn vastgelegd; doe eerst een commit:\n{changes}")
    return version


def build(tmp):
    """Eén omgeving met de compiler voor alle platformen; dat scheelt steeds 400 MB kopiëren."""
    shutil.rmtree(DIST, ignore_errors=True)
    requires = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["build-system"]["requires"]
    venv = tmp / "build"
    run("uv", "venv", "-q", venv)
    run("uv", "pip", "install", "-q", "--python", python_in(venv), *requires)
    command = ["uv", "build", "-q", "--no-build-isolation", "--python", python_in(venv)]
    print("  bronpakket")
    run(*command, "--sdist")
    for platform in TARGETS:
        print(f"  {platform}")
        run(*command, "--wheel", ASETTLEMENT_PLATFORM=platform)
    files = sorted(DIST.glob("a_settlement-*"))
    if len(files) != len(TARGETS) + 1:
        sys.exit(f"Verwacht {len(TARGETS) + 1} bestanden in dist, maar het zijn er {len(files)}")
    run("uvx", "-q", "twine", "check", "--strict", *files)
    return files


def test(tmp):
    """Test de wheel voor deze computer, buiten de projectmap: dus het pakket en niet de broncode ernaast."""
    venv, work = tmp / "test", tmp / "work"
    run("uv", "venv", "-q", venv)
    install = ["uv", "pip", "install", "-q", "--python", python_in(venv)]
    run(*install, "--no-cache", "--no-index", "--no-deps", "--find-links", DIST, "--only-binary", ":all:", "a-settlement")
    run(*install, "numpy", "pydantic", "scipy", "pytest", "matplotlib", "d-geolib")
    work.mkdir()
    shutil.copytree(ROOT / "tests", work / "tests")
    shutil.copy(ROOT / "dsettlement.py", work)
    run(python_in(venv), "-m", "pytest", "-q", "-W", "ignore", "tests", cwd=work, PYTHONPATH=os.pathsep.join([".", "tests"]))


def pypirc_problem(repository):
    """Waarom ~/.pypirc geen token voor deze repository geeft, of None als het er staat. Noemt alleen namen."""
    path = Path.home() / ".pypirc"
    if not path.exists():
        return f"{path} bestaat niet"
    config = configparser.RawConfigParser()
    try:
        config.read(path, "utf-8")
    except configparser.Error as e:
        return f"{path} is niet te lezen ({type(e).__name__}); elke regel hoort een [kop] of 'naam = waarde' te zijn"
    if not config.has_section(repository):
        return f"{path} heeft geen kop [{repository}], wel: {', '.join(f'[{s}]' for s in config.sections()) or 'geen enkele'}"
    if not config.get(repository, "password", fallback=""):
        return f"in {path} staat onder [{repository}] geen regel 'password = ...'"
    return None


def upload(files, repository):
    env = {}
    if token := os.environ.get("UV_PUBLISH_TOKEN"):
        env = {"TWINE_USERNAME": "__token__", "TWINE_PASSWORD": token}
        print("Token: uit UV_PUBLISH_TOKEN")
    elif problem := pypirc_problem(repository):
        print(f"Token: niet gevonden, want {problem}.\nTwine kijkt nu in de sleutelbos of vraagt om het token.")
    else:
        print("Token: uit ~/.pypirc")
    run("uvx", "-q", "twine", "upload", "--repository", repository, *files, **env)


def main():
    parser = argparse.ArgumentParser(description="Bouw, test en publiceer A-Settlement.")
    parser.add_argument("--test", action="store_true", help="publiceer op TestPyPI")
    parser.add_argument("--dry-run", action="store_true", help="alleen bouwen en testen")
    options = parser.parse_args()

    version = check_source()
    with tempfile.TemporaryDirectory() as folder:
        print(f"Versie {version} bouwen")
        files = build(Path(folder))
        print("Testen op deze computer")
        test(Path(folder))
    if options.dry_run:
        print(f"Klaar. De bestanden staan in {DIST}; er is niets gepubliceerd.")
        return

    repository, name = ("testpypi", "TestPyPI") if options.test else ("pypi", "PyPI")
    print(f"\nAlleen de wheel voor deze computer is getest. Een versie op {name} kun je niet vervangen.")
    if input(f"Typ {version} om te publiceren op {name}: ").strip() != version:
        sys.exit("Afgebroken; er is niets gepubliceerd.")
    upload(files, repository)
    print(f"Versie {version} staat op {name}.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"Mislukt: {' '.join(e.cmd[:4])} ... (code {e.returncode})")
