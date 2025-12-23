import os
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

# ==========================
# CONFIG
# ==========================
BASE_DIR = r"C:\Users\User\Desktop\epilepsy_detection\datasets\preprocessed"
START_SUB = 1
END_SUB = 170

TARGET_SPACING = (1.0, 1.0, 1.0)
TARGET_SHAPE = (128, 128, 128)

# ==========================
# FUNCTIONS
# ==========================
def resample_volume(volume, current_spacing, target_spacing):
    zoom_factors = [
        current_spacing[i] / target_spacing[i]
        for i in range(3)
    ]
    return zoom(volume, zoom_factors, order=1)

def z_score_normalization(volume):
    mask = volume > 0
    mean = volume[mask].mean()
    std = volume[mask].std()
    volume[mask] = (volume[mask] - mean) / (std + 1e-8)
    volume[~mask] = 0
    return volume

def crop_or_pad(volume, target_shape):
    output = np.zeros(target_shape, dtype=np.float32)

    min_shape = np.minimum(volume.shape, target_shape)
    start_src = [(volume.shape[i] - min_shape[i]) // 2 for i in range(3)]
    start_dst = [(target_shape[i] - min_shape[i]) // 2 for i in range(3)]

    output[
        start_dst[0]:start_dst[0]+min_shape[0],
        start_dst[1]:start_dst[1]+min_shape[1],
        start_dst[2]:start_dst[2]+min_shape[2]
    ] = volume[
        start_src[0]:start_src[0]+min_shape[0],
        start_src[1]:start_src[1]+min_shape[1],
        start_src[2]:start_src[2]+min_shape[2]
    ]

    return output

# ==========================
# MAIN LOOP
# ==========================
for i in range(START_SUB, END_SUB + 1):
    sub_id = f"sub-{i:05d}"
    input_path = os.path.join(BASE_DIR, sub_id, "T1_brain.nii.gz")
    output_path = os.path.join(BASE_DIR, sub_id, "T1_3d_preprocessed.nii.gz")

    if not os.path.exists(input_path):
        print(f"❌ Missing {sub_id}")
        continue

    print(f"🔄 Processing {sub_id}...")

    nii = nib.load(input_path)
    volume = nii.get_fdata()
    affine = nii.affine

    # Get voxel spacing
    current_spacing = nii.header.get_zooms()[:3]

    # 1️⃣ Resample
    volume = resample_volume(volume, current_spacing, TARGET_SPACING)

    # 2️⃣ Normalize
    volume = z_score_normalization(volume)

    # 3️⃣ Crop or pad
    volume = crop_or_pad(volume, TARGET_SHAPE)

    # Save
    new_nii = nib.Nifti1Image(volume, affine=np.eye(4))
    nib.save(new_nii, output_path)

    print(f"✅ Saved {output_path}")

print("🎉 3D preprocessing completed!")
