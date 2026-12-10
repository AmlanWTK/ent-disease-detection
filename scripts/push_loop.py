"""push_loop.py - While a long run goes on, commit and push its results every hour (no images, no weights).

Each cycle:
  1. copies the small result files of the finished v9c ensemble (metrics, predictions, report) to results/paper/v9c/;
  2. rebuilds the v1c sweep table from the finished runs (arch_sweep.py --summary-only; reads files only, no GPU);
  3. commits results/paper/sweep_v1c and results/paper/v9c if anything changed, and pushes to the branch
     `pc-v1c-results` (a separate branch, so the PC never has to pull while training; merged on the Mac).

Stops after a final cycle once the stop file exists (run_v1c.bat writes it at the end).

Usage (run_v1c.bat starts it in its own window):  python scripts/push_loop.py --every 3600
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
V9C = os.path.join(REPO, "models", "mouth_mod_v9c_dinov2_base_x10")
PATHS = ["results/paper/sweep_v1c", "results/paper/v9c"]


def log(msg):
    print(f"[push {datetime.now():%Y-%m-%d %H:%M}] {msg}", flush=True)


def git(*a, check=False):
    r = subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError((r.stdout + r.stderr).strip())
    return r


def cycle(branch):
    if os.path.exists(os.path.join(V9C, "metrics.json")):
        dst = os.path.join(REPO, "results", "paper", "v9c")
        os.makedirs(dst, exist_ok=True)
        for fn in ("metrics.json", "test_report.txt", "test_predictions.csv"):
            if os.path.exists(os.path.join(V9C, fn)):
                shutil.copy2(os.path.join(V9C, fn), os.path.join(dst, fn))
    r = subprocess.run([sys.executable, os.path.join(HERE, "arch_sweep.py"), "--summary-only",
                        "--protocols", "rel_shipped,rel_v1c,honest_v1c", "--results",
                        os.path.join("results", "paper", "sweep_v1c")], cwd=REPO, capture_output=True, text=True)
    if r.returncode:
        log("sweep summary failed (will retry next cycle): " + (r.stderr.strip().splitlines() or ["?"])[-1])
    present = [p for p in PATHS if os.path.exists(os.path.join(REPO, p))]
    if not present:
        log("nothing finished yet")
        return
    git("add", "--", *present)
    if not git("diff", "--cached", "--quiet").returncode:
        log("no new results")
        return
    try:
        git("commit", "-m", f"v1c results (auto-push {datetime.now():%Y-%m-%d %H:%M})\n\n"
            "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", check=True)
        git("push", "origin", f"HEAD:refs/heads/{branch}", check=True)
        log(f"pushed to {branch}")
    except RuntimeError as e:
        log(f"commit/push failed (will retry next cycle): {str(e)[-300:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--every", type=int, default=3600, help="Seconds between pushes")
    ap.add_argument("--branch", default="pc-v1c-results")
    ap.add_argument("--stop-file", default=os.path.join(REPO, "logs", "v1c_done.flag"))
    args = ap.parse_args()
    lock = os.path.join(REPO, "logs", "push_loop.lock")
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 60:
        log("another push loop is already running: this one exits")
        return
    log(f"pushing results every {args.every // 60} min to {args.branch}; stops when {args.stop_file} exists")
    while True:
        with open(lock, "w") as f:
            f.write(str(os.getpid()))
        stop = os.path.exists(args.stop_file)
        cycle(args.branch)
        if stop:
            log("run finished: final push done, stopping")
            return
        for _ in range(args.every // 10):
            if os.path.exists(args.stop_file):
                break
            with open(lock, "w") as f:     # heartbeat, so a second copy started by a restart exits
                f.write(str(os.getpid()))
            time.sleep(10)


if __name__ == "__main__":
    main()
