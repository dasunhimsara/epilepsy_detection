from torch.utils.data import DataLoader, random_split
from dataset_3d import BrainDataset3D

DATA_DIR = "datasets/preprocessed"
LABELS = "datasets/labels.csv"

dataset = BrainDataset3D(DATA_DIR, LABELS)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)
