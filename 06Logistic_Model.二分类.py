import torch
import torch.nn.functional as F
from torch import nn
#第一块数据准备
x_data=torch.tensor([[1.0],[2.0],[3.0]])
y_data=torch.tensor([[0],[0],[1]])
#第二块，构建模型
class LogisticRegressionModel(torch.nn.Module):
    def __init__(self):
        super(LogisticRegressionModel,self).__init__()
        self.linear=nn.Linear(1,1) #线性层
    def forward(self,x):
        y_pred=F.sigmoid(self.linear(x)) #sigmoid激活函数
        return y_pred
model=LogisticRegressionModel() #实例化模型
#第三块，构建损失函数和优化器
criterion = torch.nn.BCELoss(reduction="mean") #二分类交叉熵损失函数
optimizer = torch.optim.SGD(model.parameters(), lr=0.1) #随机梯度下降优化器
#第四块，训练模型
for epoch in range(1000): 
    y_pred = model(x_data) #前向传播
    loss = criterion(y_pred, y_data.float()) #计算损失
    print(epoch, loss.item())
    optimizer.zero_grad() #清零梯度
    loss.backward() #反向传播，计算梯度
    optimizer.step() #更新参数

#第五块，测试模型
x_test = torch.tensor([[1.0],[2.0]])
y_test = model(x_test)
print("测试数据的预测结果：", y_test.detach().numpy())
        