import argparse
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dynetplusplus import DYnetPlusPlus


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

"""提取以.tif结尾的文件名，返回序号列表"""
def _list_ids(images_dir: str, suffix: str = ".tif") -> List[str]:
    ids = []
    for name in os.listdir(images_dir):
        if name.lower().endswith(suffix):
            ids.append(os.path.splitext(name)[0])
    ids.sort()
    return ids

"""图片转灰度图，属于容错函数，一般情况下不起作用"""
def _open_grayscale(path: str) -> Image.Image:
    img = Image.open(path)
    if img.mode != "L":
        img = img.convert("L")
    return img

"""图片转RGB，也是容错函数"""
def _open_rgb(path: str) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img

"""RGB图片转张量"""
def _to_tensor_rgb(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    return torch.from_numpy(arr)

"""图片转0/1掩码"""
def _to_tensor_mask(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.uint8)
    m = (arr > 0).astype(np.float32)[None, ...]  # 1HW
    return torch.from_numpy(m)


def _resize(img: Image.Image, size: Tuple[int, int], is_mask: bool) -> Image.Image:
    resample = Image.NEAREST if is_mask else Image.BILINEAR
    return img.resize((size[1], size[0]), resample=resample)


def _random_hflip(x: torch.Tensor, p: float) -> torch.Tensor:
    if torch.rand(()) < p:
        return torch.flip(x, dims=[-1])
    return x


def _random_vflip(x: torch.Tensor, p: float) -> torch.Tensor:
    if torch.rand(()) < p:
        return torch.flip(x, dims=[-2])
    return x


def _random_rot90(x: torch.Tensor, p: float) -> torch.Tensor:
    if torch.rand(()) < p:
        k = int(torch.randint(low=0, high=4, size=()).item())
        return torch.rot90(x, k=k, dims=[-2, -1])
    return x


@dataclass(frozen=True)
class DriveSample:
    image_path: str
    gt_path: Optional[str]
    roi_path: Optional[str]


class DriveDataset(Dataset):
    """
    DRIVE 文件结构（本项目内）：
    - {root}/training/images/21_training.tif
    - {root}/training/1st_manual/21_manual1.gif         (血管标注)
    - {root}/training/mask/21_training_mask.gif         (ROI/FOV)
    test 同理：test/images + test/1st_manual + test/mask
    """

    def __init__(
        self,
        root: str,
        split: str,
        image_size: Tuple[int, int],
        augment: bool,
        use_roi_in_loss: bool,
    ) -> None:
        self.root = root
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.use_roi_in_loss = use_roi_in_loss

        base = os.path.join(root, split)
        images_dir = os.path.join(base, "images")
        gt_dir = os.path.join(base, "1st_manual")
        roi_dir = os.path.join(base, "mask")

        if not os.path.isdir(images_dir):
            raise FileNotFoundError(f"找不到 images 目录: {images_dir}")

        ids = _list_ids(images_dir, suffix=".tif")
        if len(ids) == 0:
            raise RuntimeError(f"{images_dir} 中未找到 .tif")

        samples: List[DriveSample] = []
        for _id in ids:
            img_path = os.path.join(images_dir, f"{_id}.tif")

            # id 形如 "21_training"；GT 形如 "21_manual1.gif"
            prefix = _id.split("_")[0]
            gt_path = os.path.join(gt_dir, f"{prefix}_manual1.gif") if os.path.isdir(gt_dir) else None
            roi_path = os.path.join(roi_dir, f"{_id}_mask.gif") if os.path.isdir(roi_dir) else None

            if gt_path is not None and (not os.path.isfile(gt_path)):
                gt_path = None
            if roi_path is not None and (not os.path.isfile(roi_path)):
                roi_path = None

            samples.append(DriveSample(image_path=img_path, gt_path=gt_path, roi_path=roi_path))

        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = _open_rgb(s.image_path)
        img = _resize(img, self.image_size, is_mask=False)
        x = _to_tensor_rgb(img)

        y = None
        roi = None
        if s.gt_path is not None:
            gt = _open_grayscale(s.gt_path)
            gt = _resize(gt, self.image_size, is_mask=True)
            y = _to_tensor_mask(gt)
        if s.roi_path is not None:
            m = _open_grayscale(s.roi_path)
            m = _resize(m, self.image_size, is_mask=True)
            roi = _to_tensor_mask(m)

        if self.augment:
            # 保证 image/gt/roi 同步增强
            seed = int(torch.randint(0, 2**31 - 1, size=()).item())
            torch.manual_seed(seed)
            x = _random_hflip(x, p=0.5)
            torch.manual_seed(seed)
            if y is not None:
                y = _random_hflip(y, p=0.5)
            torch.manual_seed(seed)
            if roi is not None:
                roi = _random_hflip(roi, p=0.5)

            seed = int(torch.randint(0, 2**31 - 1, size=()).item())
            torch.manual_seed(seed)
            x = _random_vflip(x, p=0.2)
            torch.manual_seed(seed)
            if y is not None:
                y = _random_vflip(y, p=0.2)
            torch.manual_seed(seed)
            if roi is not None:
                roi = _random_vflip(roi, p=0.2)

            seed = int(torch.randint(0, 2**31 - 1, size=()).item())
            torch.manual_seed(seed)
            x = _random_rot90(x, p=0.2)
            torch.manual_seed(seed)
            if y is not None:
                y = _random_rot90(y, p=0.2)
            torch.manual_seed(seed)
            if roi is not None:
                roi = _random_rot90(roi, p=0.2)

        # 统一返回，便于 loss/metrics 处理
        if y is None:
            y = torch.zeros((1, *self.image_size), dtype=torch.float32)
        if roi is None:
            roi = torch.ones((1, *self.image_size), dtype=torch.float32)

        return {
            "image": x,
            "mask": y,
            "roi": roi if self.use_roi_in_loss else torch.ones_like(roi),
            "id": os.path.basename(s.image_path),
        }


def dice_score_from_logits(logits: torch.Tensor, target: torch.Tensor, roi: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    prob = prob * roi
    target = target * roi
    num = 2.0 * torch.sum(prob * target, dim=(1, 2, 3))
    den = torch.sum(prob, dim=(1, 2, 3)) + torch.sum(target, dim=(1, 2, 3)) + eps
    return num / den


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, roi: torch.Tensor) -> torch.Tensor:
    # ROI 内计算 BCE
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * roi).sum() / (roi.sum() + 1e-6)

    dice = dice_score_from_logits(logits, target, roi).mean()
    return bce + (1.0 - dice)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    dices: List[float] = []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        roi = batch["roi"].to(device)
        out_xm, out_xd = model(x)
        d = 0.5 * dice_score_from_logits(out_xm, y, roi) + 0.5 * dice_score_from_logits(out_xd, y, roi)
        dices.extend(d.detach().cpu().numpy().tolist())
    return {"dice": float(np.mean(dices)) if len(dices) else 0.0}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    losses: List[float] = []
    for batch in tqdm(loader, desc="train", leave=False):
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        roi = batch["roi"].to(device)

        out_xm, out_xd = model(x)
        loss = 0.5 * bce_dice_loss(out_xm, y, roi) + 0.5 * bce_dice_loss(out_xd, y, roi)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.detach().cpu().item()))
    return float(np.mean(losses)) if len(losses) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=os.path.join(os.path.dirname(__file__), "DRIVE"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--image_size", type=int, nargs=2, default=[256, 256], help="H W")
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_roi_in_loss", action="store_true", help="只在 FOV/ROI 内计算 loss/metric")
    parser.add_argument("--save_dir", type=str, default=os.path.join(os.path.dirname(__file__), "runs", "drive"))
    parser.add_argument("--resume", type=str, default="", help="断点续训 ckpt 路径（默认自动用 save_dir/best.pt）")
    args = parser.parse_args()

    _seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, "best.pt")

    train_ds = DriveDataset(
        root=args.data_root,
        split="training",
        image_size=(args.image_size[0], args.image_size[1]),
        augment=True,
        use_roi_in_loss=args.use_roi_in_loss,
    )
    val_ds = DriveDataset(
        root=args.data_root,
        split="test",
        image_size=(args.image_size[0], args.image_size[1]),
        augment=False,
        use_roi_in_loss=args.use_roi_in_loss,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    model = DYnetPlusPlus(in_channels=3, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_dice = -1.0
    start_epoch = 1

    resume_path = (args.resume or ckpt_path).strip()
    if resume_path and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception:
                    pass
            if "best_dice" in ckpt:
                try:
                    best_dice = float(ckpt["best_dice"])
                except Exception:
                    pass
            if "epoch" in ckpt:
                try:
                    start_epoch = int(ckpt["epoch"]) + 1
                except Exception:
                    start_epoch = 1
            print(f"已从断点恢复: {resume_path} | start_epoch={start_epoch} | best_dice={best_dice:.4f}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        metrics = evaluate(model, val_loader, device)
        val_dice = metrics["dice"]

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "epoch": epoch,
                    "best_dice": best_dice,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                },
                ckpt_path,
            )

        print(f"Epoch {epoch:03d}/{args.epochs} | loss={train_loss:.4f} | val_dice={val_dice:.4f} | best={best_dice:.4f}")

    print(f"训练完成，best ckpt: {ckpt_path}")


if __name__ == "__main__":
    main()

