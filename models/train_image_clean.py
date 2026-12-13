import os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

df = pd.read_csv("data/clean_split.csv")
classes = sorted(df["label"].unique())
cidx = {c: i for i, c in enumerate(classes)}
df["y"] = df["label"].map(cidx)
print("Classes:", classes)

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.Grayscale(3),
                               transforms.RandomRotation(10), transforms.ToTensor(), norm])
eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.Grayscale(3),
                              transforms.ToTensor(), norm])

class CsvImages(Dataset):
    def __init__(self, d, tf):
        self.d = d.reset_index(drop=True)
        self.tf = tf
    def __len__(self):
        return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), int(r["y"])

def loader(name, tf, shuffle=False):
    d = df[df["split"] == name]
    return DataLoader(CsvImages(d, tf), batch_size=32, shuffle=shuffle, num_workers=0), len(d)

train_loader, n_train = loader("train", train_tf, True)
val_loader, n_val = loader("val", eval_tf)
test_loader, n_test = loader("test", eval_tf)
print("train/val/test:", n_train, n_val, n_test)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False
for p in model.layer4.parameters():
    p.requires_grad = True
model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(device)

opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

def evaluate(ld):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in ld:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            labels += y.tolist()
    return labels, preds

os.makedirs("models", exist_ok=True)
best = 0.0
for epoch in range(1, 11):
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
    print(f"Epoch {epoch}: train loss {total/n_train:.3f} | val acc {acc:.3f}")
    if acc > best:
        best = acc
        torch.save(model.state_dict(), "models/image_baseline_clean.pt")

model.load_state_dict(torch.load("models/image_baseline_clean.pt", map_location=device))
labels, preds = evaluate(test_loader)
print("\nTEST accuracy:", round(accuracy_score(labels, preds), 3))
print("TEST macro-F1:", round(f1_score(labels, preds, average="macro"), 3))
print(classification_report(labels, preds, target_names=classes, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(labels, preds))