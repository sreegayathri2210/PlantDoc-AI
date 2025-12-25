# src/predict_text.py
import os
import json
import torch
from typing import List, Tuple
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = "models/text_model_10"   # adjust if you saved to different folder

def load_text_model():
    """
    Returns (tokenizer, model, id2label)
    Assumes HF folder with tokenizer files and id2label.json exists in MODEL_DIR.
    """
    # load id2label
    id2label_path = os.path.join(MODEL_DIR, "id2label.json")
    if not os.path.exists(id2label_path):
        # try alternative filenames
        alt = os.path.join(MODEL_DIR, "label2id.json")
        if os.path.exists(alt):
            # invert label2id
            with open(alt, "r", encoding="utf-8") as f:
                label2id = json.load(f)
            id2label = {int(v): k for k, v in label2id.items()}
        else:
            raise FileNotFoundError(f"Missing id2label.json or label2id.json in {MODEL_DIR}")
    else:
        with open(id2label_path, "r", encoding="utf-8") as f:
            id2label = {int(k): v for k, v in json.load(f).items()}

    # tokenizer + model from local folder
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model, id2label

def predict_text_topk(text: str, tokenizer, model, id2label, topk: int = 3) -> List[Tuple[str, float]]:
    """
    Returns topk list [(label_str, prob), ...] with probabilities in [0,1].
    """
    # prepare inputs and send to device
    enc = tokenizer(text, truncation=True, padding=True, return_tensors="pt")
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        logits = out.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    top_idx = probs.argsort()[-topk:][::-1]
    return [(id2label[int(i)], float(probs[int(i)])) for i in top_idx]
