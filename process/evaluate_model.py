import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from model_3d import Simple3DCNN
from dataloader import val_loader   # IMPORTANT

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = Simple3DCNN().to(device)

checkpoint = torch.load(
    "saved_models/simple3dcnn_fcd.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Containers
y_true = []
y_pred = []
y_prob = []

# Disable gradients
with torch.no_grad():
    for x, y in val_loader:
        x = x.to(device)
        y = y.to(device)

        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)

        preds = torch.argmax(probs, dim=1)

        y_true.extend(y.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.extend(probs[:, 1].cpu().numpy())  # probability of FCD

# Convert to numpy
y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

# Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
roc_auc = roc_auc_score(y_true, y_prob)

cm = confusion_matrix(y_true, y_pred)

# Print results
print("\n📊 MODEL EVALUATION RESULTS")
print("----------------------------")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)
