import os
import torch
import torch.nn as nn
import torch.optim as optim
from model_3d import Simple3DCNN
from dataloader import train_loader

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model
model = Simple3DCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 20

# Training loop
for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f}")

# Switch to eval before saving
model.eval()

# Save model
SAVE_DIR = "saved_models"
os.makedirs(SAVE_DIR, exist_ok=True)

MODEL_PATH = os.path.join(SAVE_DIR, "simple3dcnn_fcd.pth")

torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "epochs": num_epochs
}, MODEL_PATH)

print(f"✅ Model saved successfully at: {MODEL_PATH}")
