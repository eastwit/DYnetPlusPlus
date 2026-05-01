# DYnet++ 仓库使用说明

本仓库包含 3 套相关模型代码：

- `DYnetPlusPlus/`：基于 DRIVE 数据集的血管分割训练与测试脚本（当前最完整流程）
- `Unet/`：UNet 结构与随机数据训练/推理示例
- `UnetPlusPlus/`：UNet++ 结构与随机数据训练/推理示例

## 1. 环境准备

建议 Python 3.9+。

安装依赖（最小集合）：

```bash
pip install torch torchvision numpy pillow tqdm matplotlib
```

## 2. 仓库结构说明

- `DYnetPlusPlus/DRIVE/`：DRIVE 数据集目录
- `DYnetPlusPlus/train_drive.py`：DYnet++ 训练入口
- `DYnetPlusPlus/test_drive.py`：DYnet++ 测试入口（输出预测图与 GT 图）
- `DYnetPlusPlus/runs/drive/best.pt`：默认最佳权重保存路径
- `DYnetPlusPlus/runs/drive_test_pred/`：默认测试结果输出目录

- `Unet/unet.py`：UNet 结构定义
- `Unet/train.py`：UNet 训练示例（随机数据）
- `Unet/inference_test.py`：UNet 推理示例

- `UnetPlusPlus/unetplusplus.py`：UNet++ 结构定义
- `UnetPlusPlus/train.py`：UNet++ 训练示例（随机数据）
- `UnetPlusPlus/inference_test.py`：UNet++ 推理示例

## 3. DYnet++（DRIVE）完整流程

### 3.1 数据集要求

`DYnetPlusPlus/train_drive.py` 期望数据结构如下：

```text
DYnetPlusPlus/DRIVE/
  training/
    images/*.tif
    1st_manual/*_manual1.gif
    mask/*_mask.gif
  test/
    images/*.tif
    1st_manual/*_manual1.gif
    mask/*_mask.gif
```

### 3.2 训练

在仓库根目录执行：

```bash
python DYnetPlusPlus/train_drive.py
```

常用参数：

- `--epochs`：训练轮数，默认 `80`
- `--batch_size`：批量大小，默认 `4`
- `--lr`：学习率，默认 `1e-3`
- `--image_size H W`：输入尺寸，默认 `256 256`
- `--use_roi_in_loss`：仅在 ROI/FOV 内计算 loss 与 metric
- `--save_dir`：权重保存目录，默认 `DYnetPlusPlus/runs/drive`
- `--resume`：断点恢复路径

示例：

```bash
python DYnetPlusPlus/train_drive.py --epochs 100 --batch_size 2 --use_roi_in_loss
```

训练输出：

- 最优权重默认保存到 `DYnetPlusPlus/runs/drive/best.pt`

### 3.3 测试

```bash
python DYnetPlusPlus/test_drive.py --ckpt DYnetPlusPlus/runs/drive/best.pt
```

常用参数：

- `--ckpt`：模型权重路径
- `--out_dir`：输出目录，默认 `DYnetPlusPlus/runs/drive_test_pred`
- `--image_size H W`：需与训练时一致
- `--use_roi_in_metric`：Dice 仅在 ROI/FOV 内计算

测试输出：

- `*_pred.png`：预测二值图
- `*_gt.png`：GT 可视化图

## 4. UNet 示例

说明：当前 `Unet/train.py` 使用随机合成数据做演示，不依赖真实数据集。

训练：

```bash
python Unet/train.py
```

推理测试：

```bash
python Unet/inference_test.py
```

默认读取/写入：

- 权重：`unet_full_model.pth`

## 5. UNet++ 示例

说明：当前 `UnetPlusPlus/train.py` 也使用随机合成数据做演示。

训练：

```bash
python UnetPlusPlus/train.py
```

推理测试：

```bash
python UnetPlusPlus/inference_test.py
```

默认读取/写入：

- 权重：`unetplusplus_best_model.pth`

## 6. 常见问题

1. 权重加载失败

- 确认 `--base_channels` 与训练时一致。
- 确认使用的模型文件是对应脚本保存的权重。

2. 显存不足

- 降低 `--batch_size`。
- 降低 `--image_size`，并保证训练和测试一致。

3. 找不到 DRIVE 数据

- 检查 `DYnetPlusPlus/DRIVE` 目录结构是否严格匹配第 3.1 节。

## 7. 快速命令汇总

```bash
# DYnet++ 训练
python DYnetPlusPlus/train_drive.py --use_roi_in_loss

# DYnet++ 测试
python DYnetPlusPlus/test_drive.py --ckpt DYnetPlusPlus/runs/drive/best.pt --use_roi_in_metric

# UNet 示例
python Unet/train.py
python Unet/inference_test.py

# UNet++ 示例
python UnetPlusPlus/train.py
python UnetPlusPlus/inference_test.py
```
