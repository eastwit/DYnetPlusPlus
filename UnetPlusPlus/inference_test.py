"""from unetplusplus import UnetPlusPlus
import torch

if __name__ == "__main__":
    x = torch.randn(1, 1, 256, 256)
    model = UnetPlusPlus(in_channels=1, num_classes=2)
    model.eval()
    output = model(x)
    print("输出形状:", output.shape)
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from unetplusplus import UnetPlusPlus

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UnetPlusPlus(in_channels=3, num_classes=2).to(device)
checkpoint = torch.load("unetplusplus_best_model.pth", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

test_image = torch.randn(1, 3, 256, 256).to(device)
with torch.no_grad():
    output = model(test_image) 
    pred_mask = torch.argmax(output, dim=1)
pred_mask = pred_mask.squeeze(0).cpu().numpy() 
test_image = test_image.squeeze(0).cpu().permute(1,2,0).numpy()

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Input Image")
img_display = (test_image - test_image.min()) / (test_image.max() - test_image.min())
plt.imshow(img_display)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Predicted Mask")
plt.imshow(pred_mask, cmap="jet", interpolation="nearest")
plt.axis("off")

plt.show()
