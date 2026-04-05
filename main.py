import io
import base64
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import models
import torchvision.transforms as transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Optional

app = FastAPI(title="NIH Chest X-Ray Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema"
]

# -------------------------
# Model Architecture
# -------------------------
class EfficientNetBackbone(nn.Module):
    def __init__(self, model_name="efficientnet_b0"):
        super().__init__()
        effnet = getattr(models, model_name)(weights=None)
        self.features = nn.Sequential(*list(effnet.children())[:-1])

    def forward(self, x):
        return torch.flatten(self.features(x), 1)

class ViTBackbone(nn.Module):
    def __init__(self, image_size=224, patch_size=16, embed_dim=768):
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        return torch.cat((cls, x), dim=1) + self.pos_embed

class CrossAttention(nn.Module):
    def __init__(self, eff_dim=1280, vit_dim=768, num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=vit_dim, num_heads=num_heads, batch_first=True)
        self.linear = nn.Linear(eff_dim, vit_dim)

    def forward(self, eff_feat, vit_tokens):
        q = self.linear(eff_feat).unsqueeze(1)
        out, _ = self.attn(query=q, key=vit_tokens, value=vit_tokens)
        return out.squeeze(1)

class EfficientViTHybrid(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.eff = EfficientNetBackbone()
        self.vit = ViTBackbone()
        self.cross_attn = CrossAttention()
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, x):
        return self.classifier(self.cross_attn(self.eff(x), self.vit(x)))


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self._hooks = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        probs = torch.sigmoid(output)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, probs.squeeze().cpu().detach().numpy()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
target_layer = None

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.on_event("startup")
async def load_model():
    global model, target_layer
    # ⚠️ UPDATE THIS to your local path
    checkpoint_path = "/Users/kartiken/Minor_project/best_model (7).pth"

    model = EfficientViTHybrid(num_classes=10).to(device)
    try:
        torch.serialization.add_safe_globals([
            np.dtypes.Float64DType, np.dtypes.Float32DType,
            np.dtypes.Int64DType, np.dtypes.Int32DType,
        ])
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model.load_state_dict(state_dict, strict=False)
    model.eval()

    last_conv = None
    for _, m in model.eff.features.named_modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    target_layer = last_conv
    print(f"Model ready on {device}")
def arr_to_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def build_preds(probs, threshold):
    return sorted([
        {"class": c, "probability": round(float(p), 4), "detected": bool(p >= threshold)}
        for c, p in zip(CLASS_NAMES, probs)
    ], key=lambda x: x["probability"], reverse=True)

@app.get("/health")
def health():
    return {"status": "ok", "device": str(device), "model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...), threshold: float = 0.5):
    if model is None:
        raise HTTPException(503, "Model not loaded")
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Must be an image file")

    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    with torch.no_grad():
        probs = torch.sigmoid(model(transform(img).unsqueeze(0).to(device))).squeeze().cpu().numpy()

    top = int(probs.argmax())
    return JSONResponse({
        "top_prediction": CLASS_NAMES[top],
        "top_confidence": round(float(probs[top]), 4),
        "predictions": build_preds(probs, threshold),
        "threshold": threshold,
    })

@app.post("/gradcam")
async def gradcam(file: UploadFile = File(...), class_idx: Optional[int] = None, threshold: float = 0.5):
    if model is None:
        raise HTTPException(503, "Model not loaded")
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Must be an image file")

    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    orig_np = np.array(img.resize((224, 224)))
    tensor = transform(img).unsqueeze(0).to(device)
    tensor.requires_grad = True

    gc = GradCAM(model, target_layer)
    cam, pred_idx, probs = gc.generate(tensor, class_idx)
    gc.remove_hooks()

    cam_resized = cv2.resize(cam, (224, 224))
    heatmap = cv2.cvtColor(
        cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET),
        cv2.COLOR_BGR2RGB
    )
    overlay = (0.5 * orig_np + 0.5 * heatmap).astype(np.uint8)

    return JSONResponse({
        "top_prediction": CLASS_NAMES[pred_idx],
        "top_confidence": round(float(probs[pred_idx]), 4),
        "predictions": build_preds(probs, threshold),
        "threshold": threshold,
        "original_image": arr_to_b64(orig_np),
        "heatmap_image":  arr_to_b64((cam_resized * 255).astype(np.uint8)),
        "overlay_image":  arr_to_b64(overlay),
    })
