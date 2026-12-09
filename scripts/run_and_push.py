"""
run_and_push.py - Run the remaining paper experiments unattended, then commit and push results/ to GitHub.

Steps (each one's output is shown live and saved to results/paper/logs/<step>.log; a failed step is reported and
the next one still runs):
  sweep        scripts/arch_sweep.py          retries the sweep runs that are missing (finished runs are skipped)
  external     scripts/external_eval.py       MOD models tested on the Sri Lankan Zenodo photos (inference only)
  zenodo_leak  scripts/zenodo_leak.py         patient-leak replication on the Zenodo photos (6 training runs)
  sweep_stats  scripts/sweep_stats.py         seed- and photo-level tests on the sweep (CPU, a minute)
  detector     scripts/detector_check.py      how well the copy detector finds planted copies (CPU, minutes)
  nn_test      scripts/nn_test.py             1-NN on frozen embeddings: is the leaky score copy lookup? (minutes)
  cancer_stats scripts/mod_cancer_stats.py    cancer AUROC and temperature scaling on the MOD test (CPU, seconds)
  figures      scripts/paper_figures.py       redraws the paper figures with the new results
  release      scripts/make_release.py        builds release/ (split, hashes, predictions; checks for images/paths)
  cv_benchmark scripts/cv_benchmark.py        6 networks x 3 repeats x 5 folds over all 501 photos (GPU, a night)
Before each GPU step it waits until the GPU has at least --min-free-gb of free memory (shared PC: other people's jobs),
checking every 5 minutes, so it can be started now and will begin when the GPU is free.
At the end: git add results, commit, push (if the push is refused because GitHub has newer commits: pull --rebase
--autostash, then push again). Only results/ is committed; nothing else in the working folder is touched.
Logs replace the home folder path with ~ (no user names in the repo).

Usage (repo root):
    python scripts/run_and_push.py
    python scripts/run_and_push.py --steps external,zenodo_leak --no-push
"""

import argparse
import datetime
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = sys.executable
HOME = os.path.expanduser("~")

STEPS = {
    "sweep": ("Architecture x seed sweep: retry the missing runs", True,
              [PY, "scripts/arch_sweep.py", "--data", "data/mouth/mod"]),
    "external": ("External test on the Sri Lankan Zenodo photos", True,
                 [PY, "scripts/external_eval.py", "--mod", "data/mouth/mod",
                  "--split", "data/mouth/mod/split_v1/split.csv"]),
    "zenodo_leak": ("Patient-leak replication on the Zenodo photos", True, [PY, "scripts/zenodo_leak.py"]),
    "sweep_stats": ("Sweep statistics (gap and network comparisons)", False, [PY, "scripts/sweep_stats.py"]),
    "detector": ("Copy detector check (planted copies, thresholds, closest pairs)", False,
                 [PY, "scripts/detector_check.py"]),
    "cancer_stats": ("Cancer detection and calibration on the honest MOD test", False,
                     [PY, "scripts/mod_cancer_stats.py"]),
    "nn_test": ("Nearest-neighbour test: frozen DINOv2 lookup of the closest training image (minutes)", False,
                [PY, "scripts/nn_test.py"]),
    "figures": ("Paper figures", False, [PY, "scripts/paper_figures.py"]),
    "release": ("Data release: split, hashes, predictions (no images)", False, [PY, "scripts/make_release.py"]),
    # False: cv_benchmark waits for GPU memory itself, run by run, and uses whatever is free
    "cv_benchmark": ("Repeated group cross-validation of standard networks (about one night)", False,
                     [PY, "scripts/cv_benchmark.py"]),
}


def now():
    return datetime.datetime.now().strftime("%H:%M")


def gpu_free_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        total, used = (float(x) for x in out[0].split(","))
        return (total - used) / 1024, total / 1024
    except Exception:
        return None, None


def wait_for_gpu(min_free, every=300):
    first = True
    while True:
        free, total = gpu_free_gb()
        if free is None:
            if first:
                print("  (nvidia-smi not available: not waiting for the GPU)")
            return
        if free >= min_free:
            print(f"  GPU free memory {free:.1f} of {total:.1f} GB: starting ({now()})", flush=True)
            return
        if first:
            print(f"  GPU busy: {free:.1f} of {total:.1f} GB free, need {min_free:g} GB. Other jobs are using it; "
                  f"checking every {every // 60} min (Ctrl+C to stop).", flush=True)
            first = False
        else:
            print(f"  {now()} still waiting: {free:.1f} GB free", flush=True)
        time.sleep(every)


def scrub(line):
    return line.replace(HOME, "~") if HOME and len(HOME) > 3 else line


def run_step(name, cmd, log_dir):
    path = os.path.join(log_dir, f"{name}.log")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(path, "w", encoding="utf-8") as log:
        log.write(f"# {name}: {' '.join(os.path.basename(c) if c == PY else c for c in cmd)}\n")
        log.write(f"# started {datetime.datetime.now():%Y-%m-%d %H:%M}\n")
        p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if "\r" in line:          # progress bars: keep only the last state
                line = line.rsplit("\r", 1)[-1] or "\n"
            log.write(scrub(line))
        rc = p.wait()
        log.write(f"\n# exit code {rc}, {(time.time() - t0) / 60:.1f} min\n")
    return rc, (time.time() - t0) / 60


def git(*args, check=False):
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        print("  " + out.replace("\n", "\n  "))
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed")
    return r.returncode


def push(message):
    print("\n[push] Committing results/ and pushing to GitHub...", flush=True)
    git("add", "results")
    if os.path.isdir(os.path.join(REPO, "release")):
        git("add", "release")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO).returncode == 0:
        print("  nothing new in results/ to commit")
    else:
        git("commit", "-m", message, check=True)
    if git("push") == 0:
        print("[push] done")
        return True
    print("[push] GitHub has newer commits: pulling them (your other uncommitted changes are set aside and put back)...")
    if git("pull", "--rebase", "--autostash") != 0:
        print("[push] pull failed. Fix it by hand: git status, then git pull --rebase --autostash and git push")
        return False
    if git("push") == 0:
        print("[push] done")
        return True
    print("[push] push failed: check your GitHub login, then run: git push")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--steps", default="sweep,external,zenodo_leak,sweep_stats,detector,cancer_stats,figures")
    ap.add_argument("--min-free-gb", type=float, default=float(os.environ.get("MIN_FREE_GB") or 5),
                    help="Wait until the GPU has this much free memory before each GPU step (default 5)")
    ap.add_argument("--no-wait", action="store_true", help="Do not wait for free GPU memory")
    ap.add_argument("--no-push", action="store_true", help="Run the steps but do not commit or push")
    args = ap.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        sys.exit(f"unknown step(s) {unknown}; choose from {list(STEPS)}")
    os.chdir(REPO)
    log_dir = os.path.join("results", "paper", "logs")
    os.makedirs(log_dir, exist_ok=True)

    report = []
    for k, s in enumerate(steps, 1):
        text, uses_gpu, cmd = STEPS[s]
        print(f"\n{'=' * 78}\n[{k}/{len(steps)}] {text} ({now()})\n{'=' * 78}", flush=True)
        if uses_gpu and not args.no_wait:
            wait_for_gpu(args.min_free_gb)
        try:
            rc, mins = run_step(s, cmd, log_dir)
        except KeyboardInterrupt:
            print(f"\n[{s}] stopped by Ctrl+C")
            report.append((s, "stopped", 0))
            break
        report.append((s, "ok" if rc == 0 else f"FAILED (exit code {rc})", mins))
        print(f"\n[{s}] {'finished' if rc == 0 else f'FAILED (exit code {rc}); log: {log_dir}/{s}.log'} "
              f"after {mins:.0f} min", flush=True)

    lines = [f"- {s}: {st}, {m:.0f} min" for s, st, m in report]
    with open(os.path.join(log_dir, "last_run.md"), "w", encoding="utf-8") as f:
        f.write(f"# run_and_push.py, {datetime.datetime.now():%Y-%m-%d %H:%M}\n\n" + "\n".join(lines) + "\n")
    print("\nSummary:\n" + "\n".join(lines))

    if args.no_push:
        print("\n--no-push: results not committed")
        return
    failed = [s for s, st, _ in report if st != "ok"]
    msg = "Results: " + ", ".join(s for s, _, _ in report) + (f" (failed: {', '.join(failed)})" if failed else "")
    ok = push(msg + "\n\nPushed automatically by scripts/run_and_push.py")
    sys.exit(0 if ok and not failed else 1)


if __name__ == "__main__":
    main()
