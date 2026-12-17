#!/usr/bin/env python3
"""Post-freeze follow-up: YOLO26n @ 640 px on official RDD2022 (seed 0, 50 epochs, validation only).

The run may not fit in one 12 h Kaggle session, so it is resumable:
- training stops itself at SESSION_BUDGET_SEC so /kaggle/working is still saved;
- every new last.pt is copied to /kaggle/working/resume/last.pt while training runs;
- if a last.pt is attached as an input (e.g. a private dataset holding the previous
  session's resume/last.pt), training continues from it with --resume.
RUN_STATUS.json in /kaggle/working says whether the run completed or needs another session.
"""
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

START = time.time()

EXP = "yolo26n_640"
BATCH = 16
IMGSZ = 640
EPOCHS = 50
SEED = 0

# Kaggle session cap is 12 h (weekly GPU quota 30 h); leave time for the final val pass,
# latency profile and saving. Lower this if the account has less quota left.
SESSION_BUDGET_SEC = int(8.5 * 3600)  # account had ~9.3 h quota left
STOP_GRACE_SEC = 180

REPO_DIR = Path("/tmp/road-damage-detection")
WORK_DIR = Path("/kaggle/working")
INPUT_DIR = Path("/kaggle/input")
OUT_SRC = REPO_DIR / "results" / "official_rdd2022" / "week5" / EXP / f"seed_{SEED}"
WEIGHTS = OUT_SRC / "train" / "weights"
RESUME_DIR = WORK_DIR / "resume"
# Portfolio repo (solo). Ameya course repo also has the same training scripts if needed.
REPO_URL = "https://github.com/SawantTej2912/road_damage_detection.git"


def run(cmd, cwd=None, env=None, check=True):
    print(f"\n>>> {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True, cwd=cwd, env=env)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res.returncode


def elapsed_h():
    return (time.time() - START) / 3600


def checkpoint_ok(path):
    try:
        import torch

        ck = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(ck, dict) and "epoch" in ck
    except Exception as exc:  # noqa: BLE001
        print(f"  checkpoint check failed for {path}: {exc}", flush=True)
        return False


def snapshot_last(min_age_sec=20):
    """Copy last.pt to RESUME_DIR once it has stopped changing and loads cleanly."""
    src = WEIGHTS / "last.pt"
    if not src.is_file():
        return False
    st = src.stat()
    if time.time() - st.st_mtime < min_age_sec:
        return False
    dst = RESUME_DIR / "last.pt"
    if dst.is_file() and dst.stat().st_mtime >= st.st_mtime:
        return False
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RESUME_DIR / "last.pt.tmp"
    shutil.copy2(src, tmp)
    if src.stat().st_mtime != st.st_mtime or not checkpoint_ok(tmp):
        tmp.unlink(missing_ok=True)
        return False
    os.replace(tmp, dst)
    csv = OUT_SRC / "train" / "results.csv"
    if csv.is_file():
        shutil.copy2(csv, RESUME_DIR / "results.csv")
    print(f"[resume] snapshot last.pt at {elapsed_h():.2f} h", flush=True)
    return True


def watcher(stop_event):
    while not stop_event.wait(60):
        try:
            snapshot_last()
        except Exception as exc:  # noqa: BLE001
            print(f"[resume] snapshot error: {exc}", flush=True)


def find_resume_input():
    if not INPUT_DIR.exists():
        return None
    hits = sorted(INPUT_DIR.rglob("last.pt"))
    return hits[0] if hits else None


def last_epoch(ckpt):
    try:
        import torch

        return int(torch.load(ckpt, map_location="cpu", weights_only=False).get("epoch", -1))
    except Exception:  # noqa: BLE001
        return None


def save_outputs():
    if OUT_SRC.exists():
        dst = WORK_DIR / f"{EXP}_seed{SEED}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(OUT_SRC, dst, ignore=shutil.ignore_patterns("*.pt"))
        # still keep weights for download
        if WEIGHTS.exists():
            wdst = dst / "train" / "weights"
            wdst.mkdir(parents=True, exist_ok=True)
            for name in ("best.pt", "last.pt"):
                p = WEIGHTS / name
                if p.exists():
                    shutil.copy2(p, wdst / name)
        zip_base = WORK_DIR / f"{EXP}_seed{SEED}"
        shutil.make_archive(str(zip_base), "zip", str(OUT_SRC))
        print(f"Saved outputs to {dst} and {zip_base}.zip", flush=True)
        m = OUT_SRC / "metrics.json"
        if m.exists():
            print("\n=== METRICS.JSON ===", flush=True)
            print(m.read_text(), flush=True)
    else:
        print(f"WARNING: {OUT_SRC} does not exist yet.", flush=True)


def write_status(status, **extra):
    info = {"experiment": EXP, "seed": SEED, "status": status,
            "session_hours": round(elapsed_h(), 2), **extra}
    (WORK_DIR / "RUN_STATUS.json").write_text(json.dumps(info, indent=2))
    print(f"\n=== RUN_STATUS === {json.dumps(info)}", flush=True)


def train(env, resume_ckpt):
    cmd = (
        f"python scripts/train_week5_ablation.py "
        f"--experiment {EXP} --epochs {EPOCHS} --imgsz {IMGSZ} "
        f"--batch {BATCH} --seed {SEED} "
        f"--workers 2 --device 0"
    )
    if resume_ckpt:
        cmd += f" --resume {resume_ckpt}"
    print(f"\n>>> {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, cwd=REPO_DIR, env=env, start_new_session=True)
    deadline = START + SESSION_BUDGET_SEC
    try:
        return proc.wait(timeout=max(60, deadline - time.time())), False
    except subprocess.TimeoutExpired:
        print(f"\n[budget] {elapsed_h():.2f} h used — stopping training for resume", flush=True)
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=STOP_GRACE_SEC)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        return proc.returncode, True


def main():
    run("nvidia-smi", check=False)
    run("df -h /tmp /kaggle/working", check=False)

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(f"git clone --depth 1 {REPO_URL} {REPO_DIR}")
    run("pip install -q -r requirements.txt", cwd=REPO_DIR)

    import torch
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
    else:
        raise RuntimeError("No CUDA GPU detected!")

    for attempt in range(1, 5):
        rc = run(
            "python scripts/download_rdd2022.py --output-dir /tmp/rdd_zip "
            "--extract-dir /tmp/RDD2022 --train-only",
            cwd=REPO_DIR,
            check=False,
        )
        if rc == 0:
            run("rm -f /tmp/rdd_zip/*.zip", cwd=REPO_DIR, check=False)
            break
        print(f"Download attempt {attempt} failed (rc={rc}), retrying in 15s...", flush=True)
        time.sleep(15)
    else:
        raise RuntimeError("download_rdd2022.py failed after 4 attempts")

    env = os.environ.copy()
    env["RDD2022_ROOT"] = "/tmp/RDD2022"
    env["SKIP_SMOKE"] = "1"
    run("bash scripts/run_official_dataset_pipeline.sh", cwd=REPO_DIR, env=env)
    run("python -m unittest tests/test_week5_models.py", cwd=REPO_DIR, env=env)

    # Previous session's checkpoint goes back to the run dir it was saved from (paths in the
    # checkpoint point there), so Ultralytics resumes into the same results folder.
    resume_ckpt = None
    found = find_resume_input()
    if found:
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        resume_ckpt = WEIGHTS / "last.pt"
        shutil.copy2(found, resume_ckpt)
        done = last_epoch(resume_ckpt)
        prev_csv = found.parent / "results.csv"
        if prev_csv.is_file() and done is not None:
            # Keep only epochs saved in the checkpoint; resume re-trains the interrupted one.
            # Note: Ultralytics restarts the `time` column in each session.
            lines = prev_csv.read_text().splitlines()
            kept = [lines[0]] + [l for l in lines[1:] if int(float(l.split(",")[0])) <= done + 1]
            (OUT_SRC / "train" / "results.csv").write_text("\n".join(kept) + "\n")
        print(f"[resume] input {found} (epoch index {done})", flush=True)
    else:
        print("[resume] no input checkpoint — fresh run", flush=True)

    stop = threading.Event()
    th = threading.Thread(target=watcher, args=(stop,), daemon=True)
    th.start()
    rc, budget_stop = None, False
    try:
        rc, budget_stop = train(env, resume_ckpt)
    finally:
        stop.set()
        th.join(timeout=5)
        try:
            snapshot_last(min_age_sec=0)
        except Exception as exc:  # noqa: BLE001
            print(f"[resume] final snapshot error: {exc}", flush=True)
        save_outputs()

    completed = rc == 0 and not budget_stop and (OUT_SRC / "metrics.json").is_file()
    snap = RESUME_DIR / "last.pt"
    if completed:
        write_status("completed", resumed_from=str(found) if found else None)
    elif snap.is_file():
        # Exit 0 so Kaggle keeps /kaggle/working; attach resume/last.pt to continue.
        write_status("needs_resume", budget_stop=budget_stop, returncode=rc,
                     last_epoch_index=last_epoch(snap), resume_checkpoint=str(snap))
    else:
        write_status("failed", budget_stop=budget_stop, returncode=rc)
        raise RuntimeError(f"Training failed (rc={rc}) with no checkpoint to resume from")


if __name__ == "__main__":
    main()
