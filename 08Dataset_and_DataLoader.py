import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
#第一块载入数据
class mydataset(Dataset):
    def __init__(self,datapath):
        xy=np.loadtxt("diabetes.csv.gz",delimiter=',',dtype=np.float32)
        self.len=xy.shape[0] #总行数=数据样本总个数
        self.x_data=torch.from_numpy(xy[:,:-1]) #前面所有行，除了最后一列
        self.y_data=torch.from_numpy(xy[:,-1]) #前面所有行，最后一列
    def __getitem__(self,index):
        return self.x_data[index],self.y_data[index] #调取某一个样本（数据，标签）
    def __len__(self):
        return self.len #返回样本总个数
dataset=mydataset("diabetes.csv.gz") #实例化
train_loader=DataLoader(dataset=dataset,batch_size=32,shuffle=True,num_workers=2) #创建dataloader
#第二块神经网络模型
class Model(torch.nn.Module):
    def __init__(self):
        super(Model,self).__init__()
        self.linear1 = torch.nn.Linear(8, 64)  # 增加神经元数量
        self.linear2 = torch.nn.Linear(64, 32)
        self.linear3 = torch.nn.Linear(32, 16) # 增加一个隐藏层
        self.linear4 = torch.nn.Linear(16, 1)  # 输出层
        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()
    def forward(self,x):
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        x = self.relu(self.linear3(x))
        x = self.sigmoid(self.linear4(x))  # 仅在最外层输出使用Sigmoid
        return x
model=Model()
#构造损失函数和优化器
criterion=torch.nn.BCELoss(reduction='mean')#二分类交叉熵损失函数
optimizer=torch.optim.SGD(model.parameters(),lr=0.001)
#训练模型
if __name__ == '__main__':
    for epoch in range(100):
        for i,data in enumerate(train_loader,start=0):
            inputs,labels=data
            y_pred=model(inputs)
            loss=criterion(y_pred,labels.unsqueeze(1))
            print(epoch,i,loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    