import io, base64
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from torchvision import transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

CLASSES = ["Atelectasis", "Cardiomegaly", "Effusion", "Fibrosis", "Infiltration"]

app = FastAPI(title="Explainable Chest X-ray Analysis (prototype)")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load("models/image_baseline_clean.pt", map_location="cpu"))
model.eval()
cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
prep = transforms.Compose([transforms.Resize((224, 224)), transforms.Grayscale(3),
                           transforms.ToTensor(), norm])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the file as an image.")

    x = prep(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    pred = int(probs.argmax())

    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
    rgb = np.asarray(img.resize((224, 224)).convert("L").convert("RGB"), dtype=np.float32) / 255.0
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")

    return {
        "prediction": CLASSES[pred],
        "confidence": round(float(probs[pred]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "heatmap_png_base64": base64.b64encode(buf.getvalue()).decode(),
    }