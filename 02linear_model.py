import numpy as np
import matplotlib.pyplot as plt
#数据准备
x_data =[1.0,2.0,3.0]
y_data=[2.0,4.0,6.0]
b=0.0
#前馈模型
def forward(x):
    return x*w+b
#损失函数
def loss(x,y):
    y_pred=forward(x)
    return (y_pred - y)**2

w_list =[]
mse_list=[]
for w in np.arange(0.0,4.1,0.1):
    print("w=",w)
    for x_val,y_val in zip(x_data,y_data):
        l=loss(x_val,y_val)
        l_sum=0
        l_sum+=l.item()#累加每个样本的loss
        print("\t x=",x_val,"y=",y_val,"loss=",l)
        w_list.append(w)
        mse_list.append(l_sum/3)
        print("MSE=",l_sum/3)