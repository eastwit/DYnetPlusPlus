import argparse
import os
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dynetplusplus import DYnetPlusPlus
from train_drive import DriveDataset, dice_score_from_logits


def _save_mask(arr: np.ndarray, path: str) -> None:
    arr = (arr * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def run_test(
    data_root: str,
    ckpt_path: str,
    out_dir: str,
    image_size: Tuple[int, int],
    base_channels: int,
    use_roi_in_metric: bool,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = DriveDataset(
        root=data_root,
        split="test",
        image_size=image_size,
        augment=False,
        use_roi_in_loss=use_roi_in_metric,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    model = DYnetPlusPlus(in_channels=3, base_channels=base_channels).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    dices = []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        roi = batch["roi"].to(device)
        img_id = batch["id"][0]

        xm, xd = model(x)
        # 取两个输出平均作为最终概率
        prob = torch.sigmoid(xm) * 0.5 + torch.sigmoid(xd) * 0.5

        d = dice_score_from_logits(xm, y, roi) * 0.5 + dice_score_from_logits(xd, y, roi) * 0.5
        dices.extend(d.detach().cpu().numpy().tolist())

        # 在 ROI 内保存 GT 与预测（便于对比）
        prob_np = prob[0, 0].cpu().numpy()
        gt_np = y[0, 0].cpu().numpy()
        if use_roi_in_metric:
            roi_np = roi[0, 0].cpu().numpy()
            prob_np = prob_np * roi_np
            gt_np = gt_np * roi_np

        mask_bin = (prob_np > 0.5).astype(np.float32)
        base_name = os.path.splitext(img_id)[0]

        # 预测结果
        pred_path = os.path.join(out_dir, f"{base_name}_pred.png")
        _save_mask(mask_bin, pred_path)

        # 标准答案（GT）
        gt_path = os.path.join(out_dir, f"{base_name}_gt.png")
        _save_mask(gt_np, gt_path)

    mean_dice = float(np.mean(dices)) if len(dices) else 0.0
    print(f"Test mean Dice: {mean_dice:.4f}")
    print(f"预测结果已保存到: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=os.path.join(os.path.dirname(__file__), "DRIVE"))
    parser.add_argument("--ckpt", type=str, default=os.path.join(os.path.dirname(__file__), "runs", "drive", "best.pt"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "runs", "drive_test_pred"))
    parser.add_argument("--image_size", type=int, nargs=2, default=[256, 256], help="H W（需与训练时一致）")
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--use_roi_in_metric", action="store_true", help="Dice 计算只在 ROI/FOV 内")
    args = parser.parse_args()

    run_test(
        data_root=args.data_root,
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        image_size=(args.image_size[0], args.image_size[1]),
        base_channels=args.base_channels,
        use_roi_in_metric=args.use_roi_in_metric,
    )


if __name__ == "__main__":
    main()

