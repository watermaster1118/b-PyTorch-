import torch
x_data =[1.0,2.0,3.0]
y_data=[2.0,4.0,6.0]

w_1= torch.tensor([1.0],requires_grad=True) #设置的w需要梯度信息，才能调用autograd 进行自动求导
w_2= torch.tensor([1.0],requires_grad=True)
b= torch.tensor([0.0],requires_grad=True)
#前馈模型，线性层
def forward(x):
    return x**2*w_1+x*w_2+b
#损失函数计算
#上下两个def构建了一个计算图
def loss(x,y):
    y_pred=forward(x)
    return (y_pred - y)**2
#训练模块
l_sum=0
for epoch in range(100):
    for x,y in zip(x_data,y_data):
        l=loss(x,y)
        l_sum+=l.item()
        l.backward() #反向传播，计算w的梯度
        w_1.data=w_1.data - 0.01*w_1.grad.data #更新权重
        w_2.data=w_2.data - 0.01*w_2.grad.data #更新权重
        w_1.grad.data.zero_() #清空梯度信息
        w_2.grad.data.zero_() #清空梯度信息
        b.data=b.data - 0.01*b.grad.data #更新偏置
        b.grad.data.zero_() #清空梯度信息  
    l_sum=l_sum/3 #损失函数的定义是所有样本损失的平均值
    print("progress:",epoch,"w_1=",w_1.data,"w_2=",w_2.data,"b=",b.data,"l_sum=",l_sum)


