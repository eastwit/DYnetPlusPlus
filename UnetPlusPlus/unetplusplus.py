import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.BN = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.BN(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.BN(x)
        x = self.relu(x)
        return x
	
class UnetPlusPlus(nn.Module):
	def __init__(self,in_channels=3, num_classes=1,base_channels=64): 
		super().__init__()
		self.base_channels=base_channels
		self.pool = nn.MaxPool2d(2,2)
            
		self.up1_0 = nn.ConvTranspose2d(base_channels*2, base_channels, 2,2)
		self.up2_0 = nn.ConvTranspose2d(base_channels*4, base_channels*2, 2,2)
		self.up3_0 = nn.ConvTranspose2d(base_channels*8, base_channels*4, 2,2)
		self.up1_1 = nn.ConvTranspose2d(base_channels*2, base_channels, 2,2)
		self.up2_1 = nn.ConvTranspose2d(base_channels*4, base_channels*2, 2,2)
		self.up1_2 = nn.ConvTranspose2d(base_channels*2, base_channels, 2,2)


		self.x0_0 = ConvBlock(in_channels, base_channels)  # in_channel → in_channels
		self.x1_0 = ConvBlock(base_channels, base_channels*2)
		self.x2_0 = ConvBlock(base_channels*2, base_channels*4)
		self.x3_0 = ConvBlock(base_channels*4, base_channels*8)
		
		self.x0_1 = ConvBlock(base_channels*2,base_channels)
		self.x1_1 = ConvBlock(base_channels*4,base_channels*2)
		self.x2_1 = ConvBlock(base_channels*8,base_channels*4)
		
		self.x0_2 = ConvBlock(base_channels*3,base_channels)
		self.x1_2 = ConvBlock(base_channels*6,base_channels*2)
		
		self.x0_3 = ConvBlock(base_channels*4,base_channels)
		

		self.out0 = nn.Conv2d(base_channels, num_classes, kernel_size=1)
		self.out1 = nn.Conv2d(base_channels, num_classes, kernel_size=1)
		self.out2 = nn.Conv2d(base_channels, num_classes, kernel_size=1)
		self.out3 = nn.Conv2d(base_channels, num_classes, kernel_size=1)
		
	def forward(self,x):
		conv00 = self.x0_0(x)
		conv10 = self.x1_0(self.pool(conv00))
		conv20 = self.x2_0(self.pool(conv10))
		conv30 = self.x3_0(self.pool(conv20))
		
		conv01 = self.x0_1(torch.cat([conv00,self.up1_0(conv10)],1))
		conv11 = self.x1_1(torch.cat([conv10,self.up2_0(conv20)],1))
		conv21 = self.x2_1(torch.cat([conv20,self.up3_0(conv30)],1))
		
		conv02 = self.x0_2(torch.cat([conv00,conv01,self.up1_1(conv11)],1))
		conv12 = self.x1_2(torch.cat([conv10,conv11,self.up2_1(conv21)],1)) 
		
		conv03 = self.x0_3(torch.cat([conv00,conv01,conv02,self.up1_2(conv12)],1))


		out0 = self.out0(conv01)
		out1 = self.out1(conv02)
		out2 = self.out2(conv03)
		out3 = self.out3(conv03)
		if self.training:
			return out0, out1, out2, out3
		else:
			return out3

