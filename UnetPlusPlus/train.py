import torch
import torch.nn as nn
from unetplusplus import UnetPlusPlus
import torch.optim as optim
from torch.utils.data import DataLoader,TensorDataset
import torch.nn.functional as F
#超参数设定
lr = 0.001
batch_size = 16
epochs = 10
resume = True  # 是否继续上次训练（True=继续，False=重新训练）
checkpoint_path = "unetplusplus_best_model.pth"

#加载数据集，这里进行人工合成
train_data = torch.randn(size = (batch_size*10,3,256,256))
train_labels = torch.randint(low=0, high=2, size=(batch_size * 10,256, 256)).float()
train_dataset = TensorDataset(train_data,train_labels)
train_loader = DataLoader(train_dataset,batch_size = batch_size)

#加载设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#加载模型到设备上
model = UnetPlusPlus(in_channels=3, num_classes=2).to(device)
optimizer = optim.Adam(model.parameters(),lr=lr)

start_epoch = 0
if resume:
    checkpoint = torch.load("unetplusplus_best_model.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    min_loss = checkpoint["min_loss"]
    print(f"加载成功！从 epoch {start_epoch} 继续训练")
#损失函数定义
class DiceLoss(nn.Module):
    def __init__(self,epsilon = 1e-5):
        super().__init__()
        self.epsilon = epsilon
    def forward(self,ans,label):
        total_loss = 0.0
        ans = F.softmax(ans,1)
        for c in range(ans.shape[1]):
            ans_c = ans[:,c,:,:]
            label_c = (label == c).float()
            intersection= (ans_c*label_c).sum()
            union= ans_c.sum()+label_c.sum()
            dice = (2*intersection+self.epsilon)/(union+self.epsilon)
            total_loss += 1 - dice
        return total_loss / ans.shape[1]

def combined_loss(ans,label):
    """交叉熵 + Dice 组合损失"""
    ce_loss = F.cross_entropy(ans, label.long())
    dice_loss = DiceLoss()(ans, label)
    return ce_loss + dice_loss


print(f"开始训练，设备：{device}")
if not resume:
    min_loss = 0

for epoch in range(start_epoch,epochs):
    total_loss = 0
    for i,(data,labels) in enumerate(train_loader):
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(data)
        loss_weights = [0.2, 0.3, 0.5, 1.0]
        loss = 0.0
        for out, w in zip(outputs, loss_weights):
            loss += w * combined_loss(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        print(f"Epoch [{epoch+1}/{epochs}] | Batch [{i+1}/{len(train_loader)}] | Batch Loss: {loss.item():.4f}")
    if total_loss< min_loss or min_loss == 0:
        min_loss=total_loss
        torch.save({
            "epoch": epoch+1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "min_loss": min_loss
        }, "unetplusplus_best_model.pth")
    avg_loss = total_loss / len(train_loader)
    print(f"\n==== Epoch {epoch+1} 结束 | 平均 Loss: {avg_loss:.4f} ====\n")