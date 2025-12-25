import os
import random
import json
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertModel
from tqdm import tqdm

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
DATA_PATH = "data/text_symptoms_10.csv"
MODEL_DIR = "models/text_model_10"
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

MAX_LEN = 96
BATCH_SIZE = 16
LR = 2e-5
EPOCHS = 8
USE_AMP = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------
class SymptomDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df["text"].tolist()
        self.labels = df["label"].tolist()
        self.label_map = {lbl: i for i, lbl in enumerate(sorted(set(self.labels)))}

        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        t = self.texts[idx]
        l = self.label_map[self.labels[idx]]

        enc = self.tokenizer(
            t,
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(l, dtype=torch.long)
        }

# ---------------------------------------------------------
# Model
# ---------------------------------------------------------
class DistilBERTClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.pre_classifier = nn.Linear(768, 768)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state[:, 0]
        x = self.pre_classifier(hidden)
        x = nn.ReLU()(x)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits

# ---------------------------------------------------------
# Save / Load Checkpoint
# ---------------------------------------------------------
def save_checkpoint(epoch, model, optimizer, best_f1):
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"ckpt_epoch_{epoch}.pt")
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_f1": best_f1
    }, ckpt_path)
    return ckpt_path


def load_latest_checkpoint(model, optimizer):
    ckpts = [x for x in os.listdir(CHECKPOINT_DIR) if x.endswith(".pt")]
    if not ckpts:
        return model, optimizer, 0, 0.0

    latest = sorted(ckpts)[-1]
    path = os.path.join(CHECKPOINT_DIR, latest)

    print(f"Found checkpoint: {path}")
    data = torch.load(path, map_location=DEVICE)

    model.load_state_dict(data["model_state"])
    optimizer.load_state_dict(data["optimizer_state"])

    return model, optimizer, data["epoch"], data["best_f1"]

# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------
def compute_metrics(preds, labels, num_classes):
    correct = (preds == labels).sum().item()
    acc = correct / len(labels)

    f1_scores = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum().item()
        fp = ((preds == c) & (labels != c)).sum().item()
        fn = ((preds != c) & (labels == c)).sum().item()

        if tp == 0 and (fp == 0 or fn == 0):
            f1_scores.append(0.0)
        else:
            f1 = tp / (tp + 0.5 * (fp + fn))
            f1_scores.append(f1)

    return acc, sum(f1_scores) / num_classes

# ---------------------------------------------------------
# Training
# ---------------------------------------------------------
def train():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # Train/val split
    df = df.sample(frac=1, random_state=42)
    val_size = int(0.15 * len(df))
    df_train = df.iloc[:-val_size]
    df_val = df.iloc[-val_size:]

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    train_ds = SymptomDataset(df_train, tokenizer)
    val_ds = SymptomDataset(df_val, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(train_ds.label_map)
    model = DistilBERTClassifier(num_classes).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    # Resume logic
    model, optimizer, start_epoch, best_f1 = load_latest_checkpoint(model, optimizer)
    print(f"Resume from epoch: {start_epoch}, best f1: {best_f1}")

    # -----------------------------------------------------
    # Training loop
    # -----------------------------------------------------
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        running_loss = 0

        for batch in pbar:
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=USE_AMP):
                logits = model(ids, mask)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            pbar.set_postfix({"loss": f"{running_loss/len(train_loader):.4f}"})

        # ---------------- Validation -------------------------
        model.eval()
        preds, true = [], []
        with torch.no_grad():
            for batch in val_loader:
                ids = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)

                logits = model(ids, mask)
                p = torch.argmax(logits, dim=1)

                preds.extend(p.cpu().tolist())
                true.extend(labels.cpu().tolist())

        acc, macro_f1 = compute_metrics(torch.tensor(preds), torch.tensor(true), num_classes)
        print(f"Epoch {epoch+1} | Val Acc: {acc:.4f} | Macro F1: {macro_f1:.4f}")

        # Save checkpoint
        ckpt_path = save_checkpoint(epoch, model, optimizer, best_f1)
        print(f"[Checkpoint saved] {ckpt_path}")

        # Save best
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_model.pt"))
            print(f"[Best model updated] F1 = {best_f1:.4f}")


if __name__ == "__main__":
    train()
