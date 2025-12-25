# src/train_pv.py

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataset import create_dataloaders
from model import get_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = os.path.join("models", "image")
os.makedirs(OUT_DIR, exist_ok=True)

CHECKPOINT_PATH = os.path.join(OUT_DIR, "checkpoint.pth")
BEST_MODEL_PATH = os.path.join(OUT_DIR, "base_model.pth")
LAST_MODEL_PATH = os.path.join(OUT_DIR, "model_last.pth")

def train_loop(model, train_loader, val_loader, start_epoch=1, epochs=12, lr=1e-4):
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0

    # If checkpoint exists, load optimizer and best_val_acc
    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint["best_val_acc"]
        print(f"Resuming from epoch {start_epoch} | Best val acc so far: {best_val_acc:.4f}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = total = 0
        pbar = tqdm(train_loader, desc=f"Train E{epoch}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(loss=running_loss/total, acc=correct/total)

        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        v_correct = v_total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outs = model(imgs)
                _, preds = outs.max(1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)
        val_acc = v_correct / v_total if v_total > 0 else 0.0
        print(f"Epoch {epoch} | Train loss {train_loss:.4f} | Train acc {train_acc:.4f} | Val acc {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"Saved new best model: {BEST_MODEL_PATH}")

        # Save checkpoint after each epoch
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_acc": best_val_acc
        }, CHECKPOINT_PATH)

    # Save last model
    torch.save(model.state_dict(), LAST_MODEL_PATH)
    print("Training complete.")
    print("Best val acc:", best_val_acc)

def main():
    train_loader, val_loader, test_loader, class_map = create_dataloaders(
        unified_path="data/unified", batch_size=32, img_size=224, val_frac=0.1
    )
    num_classes = len(class_map)

    # Save class map (keys as strings for JSON safety)
    with open(os.path.join(OUT_DIR, "class_map.json"), "w") as f:
        json.dump({str(k): v for k, v in class_map.items()}, f, indent=2)

    model = get_model(num_classes=num_classes, pretrained=True)

    train_loop(model, train_loader, val_loader, start_epoch=1, epochs=50, lr=1e-4)

if __name__ == "__main__":
    main()
