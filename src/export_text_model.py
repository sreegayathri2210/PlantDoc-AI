import torch
import os

CHECKPOINT = "models/text_model_10/best_model.pt"         # input
EXPORT_PATH = "models/text_model_10/final_text_model.pt"  # output


def extract_state_dict(data):
    """
    Normalize all checkpoint formats into a clean state_dict.
    Accepts:
        - {"model": ...}
        - {"state_dict": ...}
        - direct state_dict
    """

    # Case 1 — direct state_dict
    if isinstance(data, dict) and all(isinstance(k, str) for k in data.keys()):
        # Check if it's a raw state_dict (parameter keys)
        sample_key = next(iter(data.keys()))
        if sample_key.startswith(("bert", "distilbert", "classifier", "pre_classifier")):
            print("Identified raw state_dict format.")
            return data

    # Case 2 — wrapped as {"model": ...}
    if isinstance(data, dict) and "model" in data:
        print("Extracting state_dict from key: 'model'")
        return data["model"]

    # Case 3 — wrapped as {"state_dict": ...}
    if isinstance(data, dict) and "state_dict" in data:
        print("Extracting state_dict from key: 'state_dict'")
        return data["state_dict"]

    # Unknown format
    raise ValueError(
        f"Unrecognized checkpoint structure. Keys found: {list(data.keys())}"
    )


def main():
    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    print(f"Loading checkpoint: {CHECKPOINT}")
    data = torch.load(CHECKPOINT, map_location="cpu")

    state_dict = extract_state_dict(data)

    print("Saving clean inference model...")
    torch.save(state_dict, EXPORT_PATH)

    print(f"✔ Exported inference-ready DistilBERT model → {EXPORT_PATH}")


if __name__ == "__main__":
    main()
