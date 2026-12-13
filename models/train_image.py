import os, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, f1_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

ROOT = os.path.join("data", "Dataset", "data")
TRAIN_DIR = os.path.join(ROOT, "Training")
TEST_DIR = os.path.join(ROOT, "Validation")
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.Grayscale(3),
    transforms.RandomRotation(10), transforms.ToTensor(), norm])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.Grayscale(3),
    transforms.ToTensor(), norm])

# same folder, two transforms, split by index
ds_train = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
ds_val = datasets.ImageFolder(TRAIN_DIR, transform=eval_tf)
ds_test = datasets.ImageFolder(TEST_DIR, transform=eval_tf)
assert ds_train.class_to_idx == ds_test.class_to_idx
classes = ds_train.classes
print("Classes:", classes)

idx = np.random.permutation(len(ds_train))
n_val = int(0.15 * len(idx))
val_idx, train_idx = idx[:n_val], idx[n_val:]
print("train/val/test:", len(train_idx), len(val_idx), len(ds_test))

train_loader = DataLoader(Subset(ds_train, train_idx), batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(Subset(ds_val, val_idx), batch_size=32, num_workers=0)
test_loader = DataLoader(ds_test, batch_size=32, num_workers=0)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False
for p in model.layer4.parameters():
    p.requires_grad = True
model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(device)

opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

def evaluate(loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device))
            preds += out.argmax(1).cpu().tolist()
            labels += y.tolist()
    return labels, preds

os.makedirs("models", exist_ok=True)
best = 0.0
for epoch in range(1, 9):
    model.train()
    total = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
    labels, preds = evaluate(val_loader)
    acc = accuracy_score(labels, preds)
    print(f"Epoch {epoch}: train loss {total/len(train_idx):.3f} | val acc {acc:.3f}")
    if acc > best:
        best = acc
        torch.save(model.state_dict(), "models/image_baseline.pt")

model.load_state_dict(torch.load("models/image_baseline.pt", map_location=device))
labels, preds = evaluate(test_loader)
print("\nTEST accuracy:", round(accuracy_score(labels, preds), 3))
print("TEST macro-F1:", round(f1_score(labels, preds, average="macro"), 3))