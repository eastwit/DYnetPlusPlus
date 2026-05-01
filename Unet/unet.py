import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class ConvRelu(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvRelu, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x

class UNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNet, self).__init__()
        """Encoder convolutions"""
        self.conv1 = ConvRelu(in_channels, 64)
        self.conv2 = ConvRelu(64, 64)
        self.conv3 = ConvRelu(64, 128)
        self.conv4 = ConvRelu(128, 128)
        self.conv5 = ConvRelu(128, 256)
        self.conv6 = ConvRelu(256, 256)
        self.conv7 = ConvRelu(256, 512)
        self.conv8 = ConvRelu(512, 512)
        self.conv9 = ConvRelu(512,1024)

        """Decoder convolutions"""
        self.conv10 = ConvRelu(1024,1024)
        self.conv11 = ConvRelu(1024,512)
        self.conv12 = ConvRelu(512,512)
        self.conv13 = ConvRelu(512,256)
        self.conv14 = ConvRelu(256,256)
        self.conv15 = ConvRelu(256,128)
        self.conv16 = ConvRelu(128,128)
        self.conv17 = ConvRelu(128,64)
        self.conv18 = ConvRelu(64,64)

        self.conv19 = nn.Conv2d(64, out_channels, kernel_size=1, padding=0)

        """maxpooling"""
        self.maxpool = nn.MaxPool2d(kernel_size=2,stride=2)

        """up convolutions"""
        self.up_conv1 = nn.ConvTranspose2d(1024,512,kernel_size=2,stride=2)
        self.up_conv2 = nn.ConvTranspose2d(512,256,kernel_size=2,stride=2)
        self.up_conv3 = nn.ConvTranspose2d(256,128,kernel_size=2,stride=2)
        self.up_conv4 = nn.ConvTranspose2d(128,64,kernel_size=2,stride=2)

    def forward(self,x):
        conv1 = self.conv1(x)
        conv2 = self.conv2(conv1)
        conv2_uncrop = conv2
        conv2 = self.maxpool(conv2)

        conv3 = self.conv3(conv2)
        conv4 = self.conv4(conv3)
        conv4_uncrop = conv4
        conv4 = self.maxpool(conv4)

        conv5 = self.conv5(conv4)
        conv6 = self.conv6(conv5)
        conv6_uncrop = conv6
        conv6 = self.maxpool(conv6)

        conv7 = self.conv7(conv6)
        conv8 = self.conv8(conv7)
        conv8_uncrop = conv8
        conv8 = self.maxpool(conv8)
        """middle decoder convolutions"""
        conv9 = self.conv9(conv8)
        conv10 = self.conv10(conv9)
        """middle decoder convolutions"""
        conv10 = self.up_conv1(conv10)
        conv10 = self._crop_and_concat(conv8_uncrop,conv10)
        conv11 = self.conv11(conv10)
        conv12 = self.conv12(conv11)

        conv12 = self.up_conv2(conv12)
        conv12 = self._crop_and_concat(conv6_uncrop,conv12)
        conv13 = self.conv13(conv12)
        conv14 = self.conv14(conv13)

        conv14 = self.up_conv3(conv14)
        conv14 = self._crop_and_concat(conv4_uncrop,conv14)
        conv15 = self.conv15(conv14)
        conv16 = self.conv16(conv15)

        conv16 = self.up_conv4(conv16)
        conv16 = self._crop_and_concat(conv2_uncrop,conv16)
        conv17 = self.conv17(conv16)
        conv18 = self.conv18(conv17)

        y = self.conv19(conv18)
        return y
    def _crop_and_concat(self,crop,up_conv):
        _,_,h,w = up_conv.size()
        _,_,crop_h,crop_w = crop.size()
        left = (crop_w - w) // 2
        top = (crop_h - h) // 2
        crop = crop[:,:,top:top+h,left:left+w]
        x = torch.cat([crop,up_conv],dim=1)#按通道拼接
        return x


