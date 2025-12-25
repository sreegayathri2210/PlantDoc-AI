# src/eval.py
import os
import json
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from dataset import create_dataloaders
from model import get_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = os.path.join("models", "image")
os.makedirs("outputs", exist_ok=True)

def evaluate():
    _, _, test_loader, _ = create_dataloaders(unified_path="data/unified", batch_size=32, img_size=224, val_frac=0.1)
    # load class_map json if available
    class_map_file = os.path.join(OUT_DIR, "class_map.json")
    if os.path.exists(class_map_file):
        with open(class_map_file, "r") as f:
            class_map = {int(k): v for k, v in json.load(f).items()}
    else:
        # fallback
        train_folder = os.path.join("data", "unified", "train")
        classes = sorted([d for d in os.listdir(train_folder) if os.path.isdir(os.path.join(train_folder, d))])
        class_map = {i: c for i, c in enumerate(classes)}
    num_classes = len(class_map)
    model = get_model(num_classes=num_classes, pretrained=False)
    ckpt = os.path.join(OUT_DIR, "final_model.pth")
    if not os.path.exists(ckpt):
        print("final_model.pth not found. Provide model at", ckpt)
        return
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    y_true = []
    y_pred = []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            outs = model(imgs)
            preds = outs.argmax(1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    labels_list = [class_map[i] for i in range(num_classes)]
    print("Classification report:")
    print(classification_report(y_true, y_pred, target_names=labels_list, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    np.save("outputs/confusion.npy", cm)
    print("Saved confusion matrix to outputs/confusion.npy")

if __name__ == "__main__":
    evaluate()
