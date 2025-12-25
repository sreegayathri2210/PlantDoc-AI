# src/finetune_pd.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataset import create_dataloaders
from model import get_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = os.path.join("models", "image")
os.makedirs(OUT_DIR, exist_ok=True)

CKPT_PATH = os.path.join(OUT_DIR, "pd_checkpoint.pth")


def finetune(model, train_loader, val_loader, epochs=6, lr=5e-5):
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_epoch = 1
    best_val_acc = 0.0

    # --------- RESUME CHECKPOINT IF EXISTS ----------
    if os.path.exists(CKPT_PATH):
        print("Resuming training from checkpoint...")
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt["best_val_acc"]
        print(f"Resumed from epoch {start_epoch-1}, best val acc {best_val_acc:.4f}")
    # -------------------------------------------------

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = correct = total = 0

        for imgs, labels in tqdm(train_loader, desc=f"FineTune E{epoch}"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outs = model(imgs)
            loss = criterion(outs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, preds = outs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total if total > 0 else 0.0

        # ---- VALIDATION ----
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

        print(f"Epoch {epoch} | Train acc {train_acc:.4f} | Val acc {val_acc:.4f}")

        # ---- SAVE BEST MODEL ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "final_model.pth"))
            print("Saved final_model.pth")

        # ---- SAVE CHECKPOINT ----
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_acc": best_val_acc
        }, CKPT_PATH)

        print("Checkpoint saved at epoch", epoch)

    print("Fine-tuning complete. Best val acc:", best_val_acc)



def main():
    train_loader, val_loader, test_loader, class_map = create_dataloaders(
        unified_path="data/unified",
        batch_size=16,
        img_size=224,
        val_frac=0.1
    )

    num_classes = len(class_map)

    model = get_model(num_classes=num_classes, pretrained=False)

    base_ckpt = os.path.join(OUT_DIR, "base_model.pth")
    if os.path.exists(base_ckpt):
        model.load_state_dict(torch.load(base_ckpt, map_location=DEVICE))
        print("Loaded base_model.pth for fine-tuning.")
    else:
        print("base_model.pth not found. Using imagenet initialization.")

    finetune(model, train_loader, val_loader, epochs=6, lr=5e-5)


if __name__ == "__main__":
    main()
