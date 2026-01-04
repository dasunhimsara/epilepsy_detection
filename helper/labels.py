import os
import csv
from glob import glob

# ROOT DATASET PATH
DATASET_ROOT = r"C:\Users\User\Desktop\epilepsy_detection\datasets\ds004199"

# OUTPUT CSV
OUTPUT_CSV = r"C:\Users\User\Desktop\epilepsy_detection\datasets\labels.csv"

subjects = sorted(glob(os.path.join(DATASET_ROOT, "sub-*")))

labels = []

for subj_path in subjects:
    subject_id = os.path.basename(subj_path)
    anat_path = os.path.join(subj_path, "anat")

    # Look for any ROI file
    roi_files = glob(os.path.join(anat_path, "*_roi.nii.gz"))

    if len(roi_files) > 0:
        label = 1  # FCD
    else:
        label = 0  # Healthy

    labels.append([subject_id, label])

# Write CSV
with open(OUTPUT_CSV, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["subject", "label"])
    writer.writerows(labels)

print(f"✅ labels.csv created successfully with {len(labels)} subjects")
