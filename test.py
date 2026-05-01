import torch
import torch.nn as nn
import torch.nn.functional as F


# 基础卷积块：Conv -> BN -> ReLU
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


# 嵌套卷积块（UNet++核心）：多尺度特征拼接 + 卷积融合
class NestedBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_convs=2):
        super().__init__()
        layers = []
        for _ in range(num_convs):
            layers.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels
        self.convs = nn.Sequential(*layers)

    def forward(self, x):
        return self.convs(x)


# 上采样模块：转置卷积（也可替换为 Interpolate）
class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=scale_factor, stride=scale_factor)

    def forward(self, x):
        return self.up(x)


# 标准版 UNet++
class UNetPlusPlus(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, base_channels=64):
        super().__init__()
        self.num_classes = num_classes
        
        # --------------- 下采样（Encoder）---------------
        self.down0_0 = NestedBlock(in_channels, base_channels)
        self.down1_0 = NestedBlock(base_channels, base_channels*2)
        self.down2_0 = NestedBlock(base_channels*2, base_channels*4)
        self.down3_0 = NestedBlock(base_channels*4, base_channels*8)
        self.pool = nn.MaxPool2d(2, 2)

        # --------------- 嵌套连接（Nested Skip）---------------
        # 第1层嵌套
        self.up1_0 = UpSample(base_channels*2, base_channels)
        self.down0_1 = NestedBlock(base_channels*2, base_channels)  # 拼接后：base + base
        
        # 第2层嵌套
        self.up2_0 = UpSample(base_channels*4, base_channels*2)
        self.down1_1 = NestedBlock(base_channels*4, base_channels*2)  # 拼接后：2base + 2base
        self.up1_1 = UpSample(base_channels*2, base_channels)
        self.down0_2 = NestedBlock(base_channels*3, base_channels)  # 拼接后：base + base + base
        
        # 第3层嵌套
        self.up3_0 = UpSample(base_channels*8, base_channels*4)
        self.down2_1 = NestedBlock(base_channels*8, base_channels*4)  # 拼接后：4base + 4base
        self.up2_1 = UpSample(base_channels*4, base_channels*2)
        self.down1_2 = NestedBlock(base_channels*6, base_channels*2)  # 拼接后：2base + 2base + 2base
        self.up1_2 = UpSample(base_channels*2, base_channels)
        self.down0_3 = NestedBlock(base_channels*4, base_channels)  # 拼接后：base*4

        # --------------- 输出层 ---------------
        self.out0 = nn.Conv2d(base_channels, num_classes, 1)
        self.out1 = nn.Conv2d(base_channels, num_classes, 1)
        self.out2 = nn.Conv2d(base_channels, num_classes, 1)
        self.out3 = nn.Conv2d(base_channels, num_classes, 1)

    def forward(self, x):
        # 下采样
        x0_0 = self.down0_0(x)
        x1_0 = self.down1_0(self.pool(x0_0))
        x2_0 = self.down2_0(self.pool(x1_0))
        x3_0 = self.down3_0(self.pool(x2_0))

        # 第1层嵌套
        x0_1 = self.down0_1(torch.cat([x0_0, self.up1_0(x1_0)], dim=1))
        
        # 第2层嵌套
        x1_1 = self.down1_1(torch.cat([x1_0, self.up2_0(x2_0)], dim=1))
        x0_2 = self.down0_2(torch.cat([x0_0, x0_1, self.up1_1(x1_1)], dim=1))
        
        # 第3层嵌套
        x2_1 = self.down2_1(torch.cat([x2_0, self.up3_0(x3_0)], dim=1))
        x1_2 = self.down1_2(torch.cat([x1_0, x1_1, self.up2_1(x2_1)], dim=1))
        x0_3 = self.down0_3(torch.cat([x0_0, x0_1, x0_2, self.up1_2(x1_2)], dim=1))

        # 多尺度输出（Deep Supervision）
        out0 = self.out0(x0_1)
        out1 = self.out1(x0_2)
        out2 = self.out2(x0_3)
        out3 = self.out3(x0_3)  # 最终主输出

        # 训练时返回多尺度输出（用于深监督），推理时仅返回主输出
        if self.training:
            return out0, out1, out2, out3
        else:
            return out3


# 测试代码
if __name__ == "__main__":
    # 初始化模型
    model = UNetPlusPlus(in_channels=3, num_classes=2, base_channels=64)
    
    # 测试输入（B, C, H, W）
    x = torch.randn(2, 3, 256, 256)
    
    # 前向传播
    outputs = model(x)
    
    # 打印输出形状
    if model.training:
        for i, out in enumerate(outputs):
            print(f"输出{i}形状: {out.shape}")
    else:
        print(f"主输出形状: {outputs.shape}")
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params / 1e6:.2f}M")