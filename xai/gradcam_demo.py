import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

device = "cpu"
df = pd.read_csv("data/clean_split.csv")
classes = sorted(df["label"].unique())

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("models/image_baseline_clean.pt", map_location=device))
model.eval()

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
prep = transforms.Compose([transforms.Resize((224, 224)), transforms.Grayscale(3),
                           transforms.ToTensor(), norm])

cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

test = df[df["split"] == "test"].head(12)
os.makedirs("xai/outputs", exist_ok=True)

for i, (_, r) in enumerate(test.iterrows()):
    img = Image.open(r["path"]).convert("RGB")
    x = prep(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    pred = int(probs.argmax())
    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
    rgb = np.asarray(img.resize((224, 224)).convert("L").convert("RGB"), dtype=np.float32) / 255.0
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    side = np.hstack([(rgb * 255).astype(np.uint8), overlay])
    name = f"{i:02d}_true-{r['label']}_pred-{classes[pred]}_{probs[pred]:.2f}.png"
    Image.fromarray(side).save(os.path.join("xai/outputs", name))
    print(name)