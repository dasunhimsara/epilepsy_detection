import SimpleITK as sitk
import os

# Paths
input_path = r"C:\Users\User\Desktop\epilepsy_detection\datasets\preprocessed\sub-00001\T1_brain.nii.gz"
output_path = r"C:\Users\User\Desktop\epilepsy_detection\datasets\preprocessed\sub-00001\T1_n4.nii.gz"

# Load image
img = sitk.ReadImage(input_path, sitk.sitkFloat32)

# Create mask
mask = sitk.OtsuThreshold(img, 0, 1, 200)

# Apply N4
corrector = sitk.N4BiasFieldCorrectionImageFilter()
corrected = corrector.Execute(img, mask)

# Save
sitk.WriteImage(corrected, output_path)

print("✅ N4 Bias Field Correction DONE")
