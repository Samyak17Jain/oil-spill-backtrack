"""
Training script for the U-Net in model.py, to be run on a machine with a GPU
(e.g. Colab) once you've pulled a labeled dataset such as the Kaggle
"Oil Spill Detection" SAR dataset.

Not runnable in this environment: no GPU, and the dataset isn't downloaded here
(Kaggle requires an account/API token). This is provided as the concrete next
step for "swap classical thresholding for a trained model" -- point
--data-dir at a folder of (image, mask) PNG pairs and run it elsewhere.

Usage (elsewhere, with torch + a CUDA GPU):
    pip install torch
    python segmentation/train.py --data-dir /path/to/dataset --epochs 30
"""
import argparse
import os

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from model import UNet


class SarSpillDataset(Dataset):
    """Expects data_dir/images/*.png and data_dir/masks/*.png with matching filenames."""

    def __init__(self, data_dir, size=256):
        self.img_dir = os.path.join(data_dir, "images")
        self.mask_dir = os.path.join(data_dir, "masks")
        self.files = sorted(os.listdir(self.img_dir))
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        from PIL import Image

        fname = self.files[idx]
        img = Image.open(os.path.join(self.img_dir, fname)).convert("L")
        mask = Image.open(os.path.join(self.mask_dir, fname)).convert("L")
        return self.tf(img), (self.tf(mask) > 0.5).float()


def dice_loss(pred_logits, target, eps=1e-6):
    pred = torch.sigmoid(pred_logits)
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1 - ((2 * intersection + eps) / (union + eps)).mean()


def train(data_dir, epochs=30, batch_size=8, lr=1e-3, out_path="unet_spill.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SarSpillDataset(data_dir)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2)

    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad()
            logits = model(imgs)
            loss = bce(logits, masks) + dice_loss(logits, masks)
            loss.backward()
            opt.step()
            total_loss += loss.item() * imgs.size(0)
        print(f"epoch {epoch + 1}/{epochs}  loss={total_loss / len(ds):.4f}")

    torch.save(model.state_dict(), out_path)
    print(f"Saved weights to {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.lr)
