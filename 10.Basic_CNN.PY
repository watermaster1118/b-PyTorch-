import torch
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

#导入数据集
#miniset数据集手写数字识别，多分类问题维度是（1，28，28） 
#totensor将图片转换为tensor，CHW，归一化到0-1 。然后用Normalize标准化  
transforms=transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize((0.1307,),(0.3081,))])#归一化均值和标准差
train_dataset=datasets.MNIST(root='./data/mnist/',train=True,transform=transforms,download=True)
test_dataset=datasets.MNIST(root='./data/mnist/',train=False,transform=transforms,download=True)
train_loader=DataLoader(dataset=train_dataset,batch_size=64,shuffle=True)
test_loader=DataLoader(dataset=test_dataset,batch_size=64,shuffle=False)    
#训练网络模型

class SoftmaxClassifier(nn.Module):
    def __init__(self):
        super(SoftmaxClassifier,self).__init__()
        self.conv1=nn.Conv2d(1,10,kernel_size=5)#输入通道1，输出通道10，卷积核5x5
        self.conv2=nn.Conv2d(10,20,kernel_size=5)
        self.mp=nn.MaxPool2d(2)#2x2最大池化
        self.l1=nn.Linear(320,100)#全连接层，输入320个神经元，输出100个神经元，这里的320是计算出来的
        self.l2=nn.Linear(100,10)#全连接层，输入100个神经元，输出10个神经元
    def forward(self,x):
        x=F.relu(self.mp(self.conv1(x)))#卷积+池化+激活
        x=F.relu(self.mp(self.conv2(x)))#卷积+池化+激活
        x=x.view(x.size(0),-1)#展平多维的卷积图成二维，-1表示自动计算展开个数
        x=self.l1(x) 
        x=F.relu(x)
        x=self.l2(x)#最后一层不用激活函数，交叉熵损失函数自带softmax
        return x
model=SoftmaxClassifier()#实例化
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