import torch
import matplotlib.pyplot as plt
import numpy as np
from dynetplusplus import DYnetPlusPlus

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DYnetPlusPlus(in_channels=3, base_channels=32).to(device)
model.eval()
x = torch.randn(1, 3, 256, 256).to(device)
with torch.no_grad():
    output_xm, output_xd = model(x)

img_input = x[0].cpu().permute(1, 2, 0).numpy()
xm_out = output_xm[0].cpu().permute(1, 2, 0).numpy()
xd_out = output_xd[0].cpu().permute(1, 2, 0).numpy()
img_input = (img_input - img_input.min()) / (img_input.max() - img_input.min())

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.title("Input Image")
plt.imshow(img_input)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("XM Output (Channel 0)")
plt.imshow(xm_out[..., 0], cmap="jet")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("XD Output (Channel 0)")
plt.imshow(xd_out[..., 0], cmap="jet")
plt.axis("off")

plt.tight_layout()
plt.show()

print("XM 输出形状:", output_xm.shape)
print("XD 输出形状:", output_xd.shape)