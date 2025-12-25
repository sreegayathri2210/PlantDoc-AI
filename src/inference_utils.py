# src/inference_utils.py
import os
import json
import torch
from PIL import Image
from torchvision import transforms
from src.model import get_model  # your existing model factory

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = "models/image"
IMG_SIZE = 224

def load_image_model():
    """Load image CNN model and class_map (dict idx->label_str)."""
    class_map_path = os.path.join(MODEL_DIR, "class_map.json")
    if not os.path.exists(class_map_path):
        # fallback: infer from folders
        train_folder = os.path.join("data", "unified", "train")
        classes = sorted([d for d in os.listdir(train_folder) if os.path.isdir(os.path.join(train_folder, d))])
        class_map = {i: c for i, c in enumerate(classes)}
    else:
        with open(class_map_path, "r", encoding="utf-8") as f:
            class_map = {int(k): v for k, v in json.load(f).items()}

    num_classes = len(class_map)
    model = get_model(num_classes=num_classes, pretrained=False)

    ckpt = os.path.join(MODEL_DIR, "final_model.pth")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Image model checkpoint not found: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model, class_map

def predict_pil(image_pil: Image.Image, model, class_map, topk: int = 3):
    """Return list[(label_str, prob)] sorted by prob desc."""
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    img = tfm(image_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(img)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    top_idx = probs.argsort()[-topk:][::-1]
    return [(class_map[int(i)], float(probs[int(i)])) for i in top_idx]
