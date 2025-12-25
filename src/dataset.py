# src/dataset.py
import os
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split

def get_transforms(img_size=224):
    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return train_tfms, val_tfms

def create_dataloaders(unified_path="data/unified", batch_size=32, img_size=224, val_frac=0.1, num_workers=4):
    train_folder = os.path.join(unified_path, "train")
    test_folder = os.path.join(unified_path, "test")

    train_tfms, val_tfms = get_transforms(img_size)

    full_train = ImageFolder(train_folder, transform=train_tfms)
    # create validation split
    val_size = int(len(full_train) * val_frac)
    train_size = len(full_train) - val_size
    train_ds, val_ds = random_split(full_train, [train_size, val_size])

    # For test we need deterministic transforms (val_tfms)
    test_ds = ImageFolder(test_folder, transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # class map from ImageFolder
    class_map = {i: c for i, c in enumerate(full_train.classes)}
    return train_loader, val_loader, test_loader, class_map
