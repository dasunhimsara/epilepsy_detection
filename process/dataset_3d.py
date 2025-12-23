import os
import pandas as pd
import torch
import nibabel as nib
from torch.utils.data import Dataset

class BrainDataset3D(Dataset):
    def __init__(self, data_dir, label_csv):
        self.data_dir = data_dir
        self.labels = pd.read_csv(label_csv)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        row = self.labels.iloc[idx]
        subject = row["subject"]
        label = row["label"]

        img_path = os.path.join(
            self.data_dir,
            subject,
            "T1_3d_preprocessed.nii.gz"
        )

        volume = nib.load(img_path).get_fdata()
        volume = torch.tensor(volume, dtype=torch.float32)
        volume = volume.unsqueeze(0)  # (1, D, H, W)

        label = torch.tensor(label, dtype=torch.long)

        return volume, label
