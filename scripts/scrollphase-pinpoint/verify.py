"""Verify a complete release locally. Nothing is uploaded or downloaded."""

from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hashes():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    paths = set()
    for line in entries:
        expected, key = line.split("  ", 1)
        p = ROOT / key
        require(
            key not in paths
            and p.resolve().is_relative_to(ROOT)
            and p.is_file()
            and not p.is_symlink(),
            "missing or unsafe path " + key,
        )
        require(
            hashlib.sha256(p.read_bytes()).hexdigest() == expected,
            "changed file " + key,
        )
        paths.add(key)
    require(
        {
            "README.md",
            "verify.py",
            "START-HERE.html",
            "verification/replay.py",
            "evidence/reading/ranks.npz",
            "verification/sources/catalog.json",
        }
        <= paths,
        "incomplete manifest",
    )
    wheels = [p for p in paths if p.endswith(".whl")]
    require(len(wheels) == 1, "expected one wheel")
    with zipfile.ZipFile(ROOT / wheels[0]) as w:
        require(w.testzip() is None, "wheel corruption")
        py = {k for k in paths if k.startswith("src/") and k.endswith((".py", ".html"))}
        require(
            {k[4:] for k in py}
            == {k for k in w.namelist() if k.startswith("scrollphase_pinpoint/")},
            "wheel content",
        )
        for name in sorted(py):
            require(
                (ROOT / name).read_bytes() == w.read(name[4:]),
                "wheel source mismatch " + name,
            )
    allowed_unlisted = {"SHA256SUMS", "FIXES.md"}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(ROOT).as_posix()
        parts = rel.split("/")
        if ".git" in parts or "__pycache__" in parts:
            continue
        require(
            rel in paths or rel in allowed_unlisted,
            "unlisted file " + rel,
        )
    print(
        f"PASS   {len(paths)} file checksums   wheel matches the included source",
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--full",
        action="store_true",
        help="also run the CPU tests and real data replays",
    )
    cli.add_argument(
        "--installed",
        action="store_true",
        help="use the installed wheel instead of the included source",
    )
    args = cli.parse_args()
    hashes()
    env = os.environ.copy()
    if not args.installed:
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "src"), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )

    def run(*cmd):
        subprocess.run([sys.executable, "-B", *cmd], cwd=ROOT, env=env, check=True)

    run("verification/counts.py")
    if args.full:
        run("-m", "unittest", "discover", "-s", "tests")
        run("verification/reading_tests.py")
        run("verification/replay.py")
        run("verification/export.py")
        run("verification/reading.py")
    print("PASS   offline release checks complete", flush=True)


if __name__ == "__main__":
    main()
