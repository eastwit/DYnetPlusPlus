import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader,TensorDataset
from unet import UNet

#超参数设定
lr = 0.001
batch_size = 16
epochs = 10


#加载数据集,这里进行人工合成
train_data = torch.randn(size=(batch_size*10,3,572,572))
train_labels = torch.randn(size=(batch_size*10,2,388,388))
train_dataset = TensorDataset(train_data,train_labels)
train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
#加载设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#加载模型到设备上
model = UNet(in_channels=3, out_channels=2).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(),lr=lr)

print(f"开始训练,设备:{device}")
min_loss = 0
for epoch in range(epochs):
    total_loss=0
    for i, (data, labels) in enumerate(train_loader):
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        print(f"Epoch [{epoch+1}/{epochs}] | Batch [{i+1}/{len(train_loader)}] | Batch Loss: {loss.item():.4f}")
    if total_loss< min_loss or min_loss == 0:
        min_loss=total_loss
        torch.save(model, "unet_full_model.pth")
    avg_loss = total_loss / len(train_loader)
    print(f"\n==== Epoch {epoch+1} 结束 | 平均 Loss: {avg_loss:.4f} ====\n")