import torch
from unet import UNet
def main():
    unet = torch.load("unet_full_model.pth", weights_only=False)
    unet.eval()
    device = next(unet.parameters()).device

    x = torch.randn(1,3,572,572)
    x=x.to(device)
    with torch.no_grad():
        y = unet(x)
    print(f"input_shape:{x.shape}")
    print(f"output_shape:{y.shape}")
    

if __name__ == "__main__":
    main()