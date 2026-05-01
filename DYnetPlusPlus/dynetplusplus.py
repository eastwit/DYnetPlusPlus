import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """conv+BN"""
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.BN = nn.BatchNorm2d(out_channels)
    def forward(self,x):
        return self.BN(self.conv(x))

class ESB(nn.Module):
    """Encoder standard block"""
    def __init__(self,in_channels,base_channels=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2,2)
        self.conv1=ConvBlock(in_channels,base_channels)
        self.conv2=ConvBlock(base_channels,base_channels)
        self.conv3=ConvBlock(base_channels,base_channels)
        self.conv4=ConvBlock(base_channels,base_channels)
        self.singleconv1=nn.Conv2d(base_channels*2,base_channels, 3, padding=1)
        self.singleconv2=nn.Conv2d(base_channels*2,base_channels, 3, padding=1)
        self.conv5=ConvBlock(base_channels*2,base_channels)
    def forward(self,x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        m1 = torch.cat([x1,x4],1)
        m1 = self.singleconv1(m1)
        m2 = torch.cat([x2,x3],1)
        m2 = self.singleconv2(m2)
        f1 = torch.cat([m1,m2],1)
        f1 = self.conv5(f1)
        y = self.pool(f1)
        return f1,y

class DSB(nn.Module):
    """Decoder standard block"""
    def __init__(self,in_channels,base_channels=32):
        super().__init__()
        self.conv1=ConvBlock(in_channels,base_channels)
        self.conv2=ConvBlock(base_channels,base_channels)
        self.conv3=ConvBlock(base_channels*2,base_channels)
    def forward(self,x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        y = self.conv3(torch.cat([x1,x2],1))
        return y

class upsample(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels=in_channels,out_channels=out_channels,kernel_size=2,stride=2,padding=0,output_padding=0)
    def forward(self,x):
        x = self.up(x)
        return x

class DYnetPlusPlus(nn.Module):
    def __init__(self,in_channels,base_channels = 32):
        super().__init__()
        #上采样模块--Xm
        self.xm_upsample12 = upsample(base_channels*2, base_channels)
        self.xm_upsample22 = upsample(base_channels*4, base_channels*2)
        self.xm_upsample32 = upsample(base_channels*8, base_channels*4)
        self.xm_upsample42 = upsample(base_channels*16, base_channels*8)
        self.xm_upsample13 = upsample(base_channels*2, base_channels)
        self.xm_upsample23 = upsample(base_channels*4, base_channels*2)
        self.xm_upsample33 = upsample(base_channels*8, base_channels*4)
        self.xm_upsample14 = upsample(base_channels*2, base_channels)
        self.xm_upsample24 = upsample(base_channels*4, base_channels*2)
        self.xm_upsample15 = upsample(base_channels*2, base_channels)
        #上采样模块--Xd
        self.xd_upsample12 = upsample(base_channels*2, base_channels)
        self.xd_upsample22 = upsample(base_channels*4, base_channels*2)
        self.xd_upsample32 = upsample(base_channels*8, base_channels*4)
        self.xd_upsample42 = upsample(base_channels*16, base_channels*8)
        self.xd_upsample13 = upsample(base_channels*2, base_channels)
        self.xd_upsample23 = upsample(base_channels*4, base_channels*2)
        self.xd_upsample33 = upsample(base_channels*8, base_channels*4)
        self.xd_upsample14 = upsample(base_channels*2, base_channels)
        self.xd_upsample24 = upsample(base_channels*4, base_channels*2)
        self.xd_upsample15 = upsample(base_channels*2, base_channels)
        #下采样模块--encoder
        self.x11 = ESB(in_channels,base_channels)
        self.x21 = ESB(base_channels,base_channels*2)
        self.x31 = ESB(base_channels*2,base_channels*4)
        self.x41 = ESB(base_channels*4,base_channels*8)
        self.x51 = ESB(base_channels*8,base_channels*16)
        #下采样模块--decoder--Xm
        self.xm12 = DSB(base_channels*2,base_channels)
        self.xm22 = DSB(base_channels*4,base_channels*2)
        self.xm32 = DSB(base_channels*8,base_channels*4)
        self.xm42 = DSB(base_channels*16,base_channels*8)
        self.xm13 = DSB(base_channels*3,base_channels)
        self.xm23 = DSB(base_channels*6,base_channels*2)
        self.xm33 = DSB(base_channels*12,base_channels*4)
        self.xm14 = DSB(base_channels*4,base_channels)
        self.xm24 = DSB(base_channels*8,base_channels*2)
        self.xm15 = DSB(base_channels*5,base_channels)
        #下采样模块--decoder--Xd
        self.xd12 = DSB(base_channels*2,base_channels)
        self.xd22 = DSB(base_channels*4,base_channels*2)
        self.xd32 = DSB(base_channels*8,base_channels*4)
        self.xd42 = DSB(base_channels*16,base_channels*8)
        self.xd13 = DSB(base_channels*3,base_channels)
        self.xd23 = DSB(base_channels*6,base_channels*2)
        self.xd33 = DSB(base_channels*12,base_channels*4)
        self.xd14 = DSB(base_channels*4,base_channels)
        self.xd24 = DSB(base_channels*8,base_channels*2)
        self.xd15 = DSB(base_channels*5,base_channels)
        self.last_layer1 = nn.Conv2d(base_channels, 1, kernel_size=1)
        self.last_layer2 = nn.Conv2d(base_channels, 1, kernel_size=1)
    def forward(self,x):
        """backbone encoder"""
        x11,y11 = self.x11(x)
        x21,y21 = self.x21(y11)
        x31,y31 = self.x31(y21)
        x41,y41 = self.x41(y31)
        x51,_ = self.x51(y41)
        
        """Xm Decoder"""
        xm12 = self.xm12(torch.cat([x11,self.xm_upsample12(x21)],1))
        xm22 = self.xm22(torch.cat([x21,self.xm_upsample22(x31)],1))
        xm32 = self.xm32(torch.cat([x31,self.xm_upsample32(x41)],1))
        xm42 = self.xm42(torch.cat([x41,self.xm_upsample42(x51)],1))

        xm13 = self.xm13(torch.cat([x11,xm12,self.xm_upsample13(xm22)],1))
        xm23 = self.xm23(torch.cat([x21,xm22,self.xm_upsample23(xm32)],1))
        xm33 = self.xm33(torch.cat([x31,xm32,self.xm_upsample33(xm42)],1))

        xm14 = self.xm14(torch.cat([x11,xm12,xm13,self.xm_upsample14(xm23)],1))
        xm24 = self.xm24(torch.cat([x21,xm22,xm23,self.xm_upsample24(xm33)],1))

        xm15 = self.xm15(torch.cat([x11,xm12,xm13,xm14,self.xm_upsample15(xm24)],1))
        xm_out = self.last_layer1(xm15)


        """Xm Decoder"""
        xd12 = self.xd12(torch.cat([x11,self.xd_upsample12(x21)],1))
        xd22 = self.xd22(torch.cat([x21,self.xd_upsample22(x31)],1))
        xd32 = self.xd32(torch.cat([x31,self.xd_upsample32(x41)],1))
        xd42 = self.xd42(torch.cat([x41,self.xd_upsample42(x51)],1))

        xd13 = self.xd13(torch.cat([x11,xd12,self.xd_upsample13(xd22)],1))
        xd23 = self.xd23(torch.cat([x21,xd22,self.xd_upsample23(xd32)],1))
        xd33 = self.xd33(torch.cat([x31,xd32,self.xd_upsample33(xd42)],1))

        xd14 = self.xd14(torch.cat([x11,xd12,xd13,self.xd_upsample14(xd23)],1))
        xd24 = self.xd24(torch.cat([x21,xd22,xd23,self.xd_upsample24(xd33)],1))

        xd15 = self.xd15(torch.cat([x11,xd12,xd13,xd14,self.xd_upsample15(xd24)],1))
        xd_out = self.last_layer2(xd15)

        return xm_out, xd_out









        