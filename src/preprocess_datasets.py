# src/preprocess_datasets.py
import os
import shutil
from sklearn.model_selection import train_test_split

# Paths (relative to project root)
PV_PATH = os.path.join("data", "plantvillage")
PD_PATH = os.path.join("data", "plantdoc")
OUT_PATH = os.path.join("data", "unified")

VALID_EXT = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

def safe_mkdir(p):
    os.makedirs(p, exist_ok=True)

def list_images(folder):
    return [os.path.join(folder, f) for f in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, f)) and os.path.splitext(f)[1] in VALID_EXT]

def clean_class_name(name):
    name = name.strip().lower()
    name = name.replace(" ", "_").replace("-", "_").replace("/", "_")
    return name

def copy_images_to(dst_dir, img_paths):
    safe_mkdir(dst_dir)
    for p in img_paths:
        try:
            shutil.copy2(p, os.path.join(dst_dir, os.path.basename(p)))
        except Exception as e:
            print(f"Failed copying {p}: {e}")

def process_plantvillage():
    if not os.path.exists(PV_PATH):
        print("PlantVillage folder not found:", PV_PATH)
        return
    print("Processing PlantVillage...")
    for cls in os.listdir(PV_PATH):
        cls_dir = os.path.join(PV_PATH, cls)
        if not os.path.isdir(cls_dir):
            continue
        imgs = list_images(cls_dir)
        if not imgs:
            continue
        cls_name = clean_class_name(cls)
        train_imgs, test_imgs = train_test_split(imgs, test_size=0.2, random_state=42)
        copy_images_to(os.path.join(OUT_PATH, "train", cls_name), train_imgs)
        copy_images_to(os.path.join(OUT_PATH, "test", cls_name), test_imgs)
    print("PlantVillage processed.")

def process_plantdoc():
    if not os.path.exists(PD_PATH):
        print("PlantDoc folder not found:", PD_PATH)
        return
    print("Processing PlantDoc...")
    # If PlantDoc has train/val/test structure:
    for split in ["train", "val", "test"]:
        split_path = os.path.join(PD_PATH, split)
        if not os.path.exists(split_path):
            continue
        for cls in os.listdir(split_path):
            cls_dir = os.path.join(split_path, cls)
            if not os.path.isdir(cls_dir):
                continue
            cls_name = clean_class_name(cls)
            out_split = "test" if split == "test" else "train"
            copy_images_to(os.path.join(OUT_PATH, out_split, cls_name), list_images(cls_dir))

    # Some PlantDoc versions have mixed layout; attempt a catch-all for remaining images
    for sub in os.listdir(PD_PATH):
        sub_path = os.path.join(PD_PATH, sub)
        if os.path.isdir(sub_path) and sub not in {"train", "val", "test"}:
            # Try treat folder name as class
            cls_name = clean_class_name(sub)
            copy_images_to(os.path.join(OUT_PATH, "train", cls_name), list_images(sub_path))

    print("PlantDoc processed.")

def main():
    safe_mkdir(OUT_PATH)
    process_plantvillage()
    process_plantdoc()
    print("Unification complete. Check data/unified/train and data/unified/test")

if __name__ == "__main__":
    main()