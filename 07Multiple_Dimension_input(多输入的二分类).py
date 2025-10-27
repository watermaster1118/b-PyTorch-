import numpy as np
import torch
#准备数据
xy= np.loadtxt("diabetes.csv.gz",delimiter=",",dtype=np.float32)
x_data= torch.from_numpy(xy[:,:-1])#取前面所有行，除了最后一列的所有列作为输入创建tensor
y_data= torch.from_numpy(xy[:,[-1]])#取前面所有行，最后一列作为输出，创建tensor

#训练模型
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
optimizer=torch.optim.Adam(model.parameters(),lr=0.01)

#训练模型
for epoch in range(1000):
    y_pred=model(x_data)
    loss=criterion(y_pred,y_data)
    print(epoch,loss.item())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()