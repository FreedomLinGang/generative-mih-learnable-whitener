"""Run Stage A -> B -> C sequentially at 256."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", type=str, default=None)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--preview", type=int, default=4)
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--skip-c", action="store_true")
    args = ap.parse_args()

    common = []
    if args.imgs:
        common += ["--imgs", args.imgs]
    common += ["--preview", str(args.preview)]

    def run(script, extra=None):
        cmd = [PY, str(ROOT / script)] + common + (extra or [])
        print("\n>>>", " ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=str(ROOT))

    if not args.skip_a:
        run("run_stage_a.py", ["--which", "flux", "sd15"])
    if not args.skip_b:
        run("run_stage_b.py", ["--steps", str(args.steps), "--backend", "ddim", "rf_proxy"])
    if not args.skip_c:
        run("run_stage_c.py", ["--steps", str(args.steps), "--f2", "auto"])
    print("\nAll requested stages finished. See outputs/")


if __name__ == "__main__":
    main()
