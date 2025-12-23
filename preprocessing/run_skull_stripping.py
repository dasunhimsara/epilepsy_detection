import os
import subprocess
from glob import glob

DATASET_DIR = r"C:\Users\User\Desktop\epilepsy_detection\datasets\processed"
OUTPUT_DIR = r"C:\Users\User\Desktop\epilepsy_detection\datasets\preprocessed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

subjects = sorted(glob(os.path.join(DATASET_DIR, "sub-*")))

for subj in subjects:
    subj_name = os.path.basename(subj)
    t1_path = os.path.join(subj, "T1.nii.gz")

    if not os.path.exists(t1_path):
        print(f"Missing T1 for {subj_name}, skipping.")
        continue

    out_subj = os.path.join(OUTPUT_DIR, subj_name)
    out_brain = os.path.join(out_subj, "T1_brain.nii.gz")

    # ✅ SKIP if output already exists
    if os.path.exists(out_brain):
        print(f"✓ {subj_name} already processed, skipping.")
        continue

    os.makedirs(out_subj, exist_ok=True)

    cmd = [
        "hd-bet",
        "-i", t1_path,
        "-o", out_brain,
        "-device", "cpu"
    ]

    print(f"🔄 Processing {subj_name}...")
    subprocess.run(cmd)
    print(f"✅ Completed {subj_name}")

print("\n✅ Skull stripping DONE for all subjects (CPU mode)!")