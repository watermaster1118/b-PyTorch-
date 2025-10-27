'''Inception模块用于将输入数据并行处理，通过多个不同大小的卷积核提取多尺度特征，然后将这些特征拼接在一起，形成更丰富的表示。
要注意将重复的网络封装为函数，以便在需要时多次调用。'''
import torch
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
#miniset数据集手写数字识别，多分类问题维度是（1，28，28） 
#导入数据集
#miniset数据集手写数字识别，多分类问题维度是（1，28，28） 
#totensor将图片转换为tensor，CHW，归一化到0-1 。然后用Normalize标准化  
transforms=transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize((0.1307,),(0.3081,))])#归一化均值和标准差
train_dataset=datasets.MNIST(root='./data/mnist/',train=True,transform=transforms,download=True)
test_dataset=datasets.MNIST(root='./data/mnist/',train=False,transform=transforms,download=True)
train_loader=DataLoader(dataset=train_dataset,batch_size=64,shuffle=True)
test_loader=DataLoader(dataset=test_dataset,batch_size=64,shuffle=False)    
#设计Inception模块
class InceptionA(nn.Module):
    def __init__(self,in_channels):
        super(InceptionA,self).__init__()
        #分支一
        self.branch1x1=nn.Conv2d(in_channels,16,kernel_size=1)#第一个分支的方法
        #分支二
        self.branch5x5_1=nn.Conv2d(in_channels,16,kernel_size=1)#第二个分支的第一次卷积
        self.branch5x5_2=nn.Conv2d(16,24,kernel_size=5,padding=2)#第二个分支的第二次卷积,kenrsize=5时，padding=2保持尺寸WH不变
        #分支三
        self.branch3x3_1=nn.Conv2d(in_channels,16,kernel_size=1)#第三个分支的第一次卷积
        self.branch3x3_2=nn.Conv2d(16,24,kernel_size=3,padding=1)#第三个分支的第二次卷积
        self.branch3x3_3=nn.Conv2d(24,24,kernel_size=3,padding=1)#第三个分支的第三次卷积
        #分支四
        self.avg_pool=nn.AvgPool2d(kernel_size=3,stride=1,padding=1)#第四个分支的平均池化
        self.branch_pool=nn.Conv2d(in_channels,24,kernel_size=1)#第四个分支的卷积
    def forward(self,x):
        #分支一
        branch1x1=F.relu(self.branch1x1(x))
        #分支二
        branch5x5=F.relu(self.branch5x5_1(x))
        branch5x5=F.relu(self.branch5x5_2(branch5x5))
        #分支三
        branch3x3=F.relu(self.branch3x3_1(x))
        branch3x3=F.relu(self.branch3x3_2(branch3x3))
        branch3x3=F.relu(self.branch3x3_3(branch3x3))
        #分支四
        branch_pool=F.relu(self.avg_pool(x))
        branch_pool=F.relu(self.branch_pool(branch_pool))
        #拼接输出
        outputs=[branch1x1,branch5x5,branch3x3,branch_pool]
        return torch.cat(outputs,1)#在通道维度上拼接
#设计完整的GoogleNet网络（训练网络模型）con1---inceptiona---con2---inceptionaA---mp---l1---l2
class GoogleNet(nn.Module):
    def __init__(self):
        super(GoogleNet,self).__init__()
        self.conv1=nn.Conv2d(1,10,kernel_size=5)#输入通道1，输出通道10，卷积核5x5
        self.incep1=InceptionA(in_channels=10)#第一个Inception模块，输入通道10
        self.conv2=nn.Conv2d(88,20,kernel_size=5)#输入通道88，输出通道20，卷积核5x5,因为第一个inception模块输出通道是88
        self.incep2=InceptionA(in_channels=20)#第二个Inception模块，输入通道20
        self.mp=nn.MaxPool2d(2)#2x2最大池化
        self.l1=nn.Linear(8800,100)#全连接层，输入8800个神经元，输出100个神经元，这里的1408是计算出来的，以一批为例:1x28x28个总输入像素，经过conv1变成10x24x24，经过incep1变成88x24x24，经过conv2变成20x20x20，经过incep2变成88x20x20，经过mp变成88x10x10，共计88*10*10=8800个神经元
        self.l2=nn.Linear(100,10)#全连接层，输入100个神经元，输出10个神经元
        self.relu=nn.ReLU()
    def forward(self,x):
        in_size=x.size(0)#获取当前batch的大小
        x=self.conv1(x)
        x=self.relu(x)
        x=self.incep1(x)  #inception已经relu激活过了 
        x=self.conv2(x)
        x=self.relu(x)
        x=self.incep2(x)  #inception已经relu激活过了
        x=self.mp(x)
        x=x.view(in_size,-1)#展平多维的卷积图成二维，-1表示自动计算展开个数
        x=self.l1(x)
        x=self.relu(x)
        x=self.l2(x)#最后一层不用激活函数，交叉熵损失函数自带softmax
        return x
model=GoogleNet()#实例化
#损失函数和优化器
criterion=nn.CrossEntropyLoss(reduction='mean')#交叉熵损失函数,这个函数自带softmax激活
optimizer=optim.SGD(model.parameters(),lr=0.01,momentum=0.5)#随机梯度下降优化器,带一个冲量
#训练模型，封装成函数
def train(epoch):
    running_loss=0.0
    for batch_idx,data in enumerate(train_loader,0): #每次从数据加载器中取一批数据，带批次索引，遍历所有
        inputs,labels=data #inputs是图片数据，labels是图片对应的标签。称之为训练对
        #前向传播，反向传播，更新参数
        optimizer.zero_grad()#清零梯度
        outputs=model(inputs)#前向传播
        loss=criterion(outputs,labels)#计算损失
        loss.backward()#反向传播
        optimizer.step()#更新参数,model.parameters()中的参数都会更新
        running_loss+=loss.item()
        if batch_idx %100==99:
            print('[%d,%5d] loss:%.3f'%(epoch+1,batch_idx+1,running_loss/100))
            running_loss=0.0
#测试模型
def test():
    correct=0
    total=0
    with torch.no_grad():#测试时不需要计算梯度，节省内存
        for data in test_loader:
            images,labels=data
            outputs=model(images)#得到的是一个向量64x10,每行值代表对应类别的得分
            _,predicted=torch.max(outputs.data,1)#取每行最大值的索引作为预测类别
            total+=labels.size(0)#labels.size的形状是64x10，size.(0)=64 这用于计算总测试样本数量
            correct+=(predicted==labels).sum().item() #逐行比较，true就+1，最后求和
    print('Accuracy on test set:%d %%'%(100*correct/total))
#运行训练和测试
if __name__=='__main__':
    for epoch in range(10):#训练10个epoch
        train(epoch)
        test()  