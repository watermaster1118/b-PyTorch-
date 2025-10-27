#第一块，构建/导入数据集
import torch
x_data=torch.tensor([[1.0],[2.0],[3.0]])#这个标识一批数据，有3个样本，每个样本1个特征
y_data=torch.tensor([[2.0],[4.0],[6.0]])#pytorch用mini_bartch的形式存储数据，即使只有一个样本，也需要是二维的，将样本批量化，所以要用到矩阵乘法

w_1= torch.tensor([1.0],requires_grad=True) #设置的w需要梯度信息，才能调用autograd 进行自动求导
w_2= torch.tensor([1.0],requires_grad=True)
b= torch.tensor([0.0],requires_grad=True)

#第二块，构建模型，这里是一个线性层的构造
class LinearModel(torch.nn.Module):
    def __init__(self):
        super(LinearModel,self).__init__()
        self.linear = torch.nn.Linear(1,1)#输入一维输出一维的一个线性单元,nn.Linear会自动初始化w和b，且包含这两个变量
    def forward(self,x):
        y_pred=self.linear(x)
        return y_pred
model=LinearModel()#实例化模型

#第三块，构建损失和优化器
criterion=torch.nn.MSELoss(size_average=False)#均方误差损失函数
optimizer=torch.optim.SGD(model.parameters(),lr=0.01)#随机梯度下降优化器，传入模型的参数和学习率,model.parameters()会返回模型的所有需要训练的参数

#第四块，训练模型
for epoch in range(500):
    y_pred=model(x_data)#前向传播
    loss=criterion(y_pred,y_data)#计算损失
    print(epoch,loss.item())
    optimizer.zero_grad()#清零梯度
    loss.backward()#反向传播，计算梯度
    optimizer.step()#更新参数
print('w=',model.linear.weight.item())
print('b=',model.linear.bias.item())

#第五块，测试模型
x_test=torch.tensor([[4.0]])
y_test=model(x_test)#此时model中的w，b已经是训练好的参数
print('y_pred=',y_test.data)