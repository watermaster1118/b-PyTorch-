'''残差网络用于当前深度神经网络训练时，随着网络层数的增加，训练误差反而增大的问题。
残差网络通过引入跨层连接，允许梯度直接传播到更早的层，从而缓解梯度消失问题，促进更深层网络的训练。
残差网络的核心思想是学习残差映射，即让网络学习输入与输出之间的差异，而不是直接学习输入到输出的映射。
这样可以使得网络更容易优化，因为学习残差通常比直接学习完整映射更简单。
残差块通常包含两个或多个卷积层，并通过跳跃连接将输入直接添加到输出。
这种结构允许信息在网络中更自由地流动，减少了训练深层网络时的困难。
残差网络在图像分类、目标检测等任务中表现出色，成为深度学习中的重要架构之一。'''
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
#设计ResNet模块
class ResidualBlock(nn.Module):
    def __init__(self,channels):
        super(ResidualBlock,self).__init__()
        self.conv1=nn.Conv2d(channels,channels,kernel_size=3,padding=1)
        self.conv2=nn.Conv2d(channels,channels,kernel_size=3,padding=1)#两个卷积层不改变CHW尺寸
        self.relu=nn.ReLU()
    def forward(self,x):
        y=self.conv1(x)
        y=self.relu(y)
        y=self.conv2(y)
        y=y+x#残差连接,要求能相加，需要x的CHW保持不变
        y=self.relu(y)
        return y
#设计完整的ResNet网络（训练网络模型）x---conv1---relu---pooling---residualblock---conv2---relu---pooling---residualblock---LinearLayer
class ResNet(nn.Module):
    def __init__(self):
        super(ResNet,self).__init__()
        self.conv1=nn.Conv2d(1,16,kernel_size=5)#输入通道1，输出通道16，卷积核5x5
        self.relu=nn.ReLU()#可不写，可以在forward里直接用F.relu
        self.pooling=nn.MaxPool2d(2)#2x2最大池化
        self.rblock1=ResidualBlock(channels=16)#第一个ResNet模块，输入通道16
        self.conv2=nn.Conv2d(16,32,kernel_size=5)#输入通道16，输出通道32，卷积核5x5
        #relu
        #pooling
        self.rblock2=ResidualBlock(channels=32)#第二个ResNet模块，输入通道32
        self.fc=nn.Linear(32*4*4,10)#全连接层，输入特征32*4*4，输出特征10

    def forward(self,x):
        in_size=x.size(0)#获取当前batch的大小
        x=self.conv1(x)
        x=self.relu(x)
        x=self.pooling(x)
        x=self.rblock1(x)
        x=self.conv2(x)
        x=self.relu(x)
        x=self.pooling(x)
        x=self.rblock2(x)
        x=x.view(in_size,512)#展平多维的卷积图成（batch_size，特征数）
        x=self.fc(x)
        return x
model=ResNet()#实例化网络模型   
#定义损失函数和优化器
criterion=nn.CrossEntropyLoss()#多分类交叉熵损失函数
optimizer=optim.SGD(model.parameters(),lr=0.01,momentum=0.5)#随机梯度下降优化器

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

        

   