#!/usr/bin/env python3
"""Official RDD2022 combined ablation: P2 + attention @ 800 px (seed 0, 50 epochs)."""
import os
import shutil
import subprocess
from pathlib import Path

EXP = "combined_800"
BATCH = 8
IMGSZ = 800
EPOCHS = 50
SEED = 0
PATIENCE = 20

REPO_DIR = Path("/tmp/road-damage-detection")
WORK_DIR = Path("/kaggle/working")
OUT_SRC = REPO_DIR / "results" / "official_rdd2022" / "week5" / EXP / f"seed_{SEED}"
# Portfolio repo (solo). Ameya course repo also has the same training scripts if needed.
REPO_URL = "https://github.com/SawantTej2912/road_damage_detection.git"


def run(cmd, cwd=None, env=None, check=True):
    print(f"\n>>> {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True, cwd=cwd, env=env)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res.returncode


def save_outputs():
    if OUT_SRC.exists():
        dst = WORK_DIR / f"{EXP}_seed{SEED}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(OUT_SRC, dst, ignore=shutil.ignore_patterns("*.pt"))
        # still keep weights for download
        wsrc = OUT_SRC / "train" / "weights"
        if wsrc.exists():
            wdst = dst / "train" / "weights"
            wdst.mkdir(parents=True, exist_ok=True)
            for name in ("best.pt", "last.pt"):
                p = wsrc / name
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
        import time as _t
        _t.sleep(15)
    else:
        raise RuntimeError("download_rdd2022.py failed after 4 attempts")

    env = os.environ.copy()
    env["RDD2022_ROOT"] = "/tmp/RDD2022"
    env["SKIP_SMOKE"] = "1"
    run("bash scripts/run_official_dataset_pipeline.sh", cwd=REPO_DIR, env=env)
    run("python -m unittest tests/test_week5_models.py", cwd=REPO_DIR, env=env)

    try:
        run(
            f"python scripts/train_week5_ablation.py "
            f"--experiment {EXP} --epochs {EPOCHS} --imgsz {IMGSZ} "
            f"--batch {BATCH} --seed {SEED} --patience {PATIENCE} "
            f"--workers 2 --device 0",
            cwd=REPO_DIR,
            env=env,
        )
    finally:
        save_outputs()


if __name__ == "__main__":
    main()
