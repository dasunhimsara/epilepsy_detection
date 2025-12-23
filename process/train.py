import torch
import torch.nn as nn
import torch.optim as optim
from model_3d import Simple3DCNN
from dataloader import train_loader, val_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Simple3DCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(20):
    model.train()
    train_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f}")
