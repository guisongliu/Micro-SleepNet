import torch
import math
import torch.nn as nn
from torch import Tensor
from torch.nn import functional

#ECA+空间注意力机制模块
class ECA_SP_Layer(nn.Module):
    def __init__(self,c, b=1, gamma=2,spatial_kernel=7):#c代表channel
        super(ECA_SP_Layer, self).__init__()

        # #channel attention
        t = int(abs((math.log(c, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        #self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.conv1 = nn.Conv1d(1, 1, kernel_size=k, padding=int(k / 2), bias=False)

        # spatial attention
        self.conv = nn.Conv1d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        #7*7卷积核效果更好,conv前后feature map尺寸不变
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        #ECA
        gap= self.avg_pool(x)#平均池化
        gap = self.conv1(gap.transpose(-1, -2)).transpose(-1, -2)#.transpose转置

        # gmp=self.max_pool(x)#最大池化
        # gmp = self.conv1(gmp.transpose(-1, -2)).transpose(-1, -2)

        channel_out = self.sigmoid(gap)#两池化结果直接相加
        x = channel_out * x#channel attention重标定feature map

        #CBAM spatial attention
        #按维度dim返回最大值以及最大值的索引
        max_out_sp, _ = torch.max(x, dim=1, keepdim=True)#dim=1表示取每一个特征点channel方向的最大值
        avg_out_sp = torch.mean(x, dim=1, keepdim=True)#keepdim=True表示输出和输入的维度一样
        attention_cat=torch.cat([max_out_sp, avg_out_sp], dim=1)#dim=1，沿着channel维度拼接
        spatial_out = self.sigmoid(self.conv(attention_cat))
        x = spatial_out * x#spatial attention与经channel attention重标定后的feature map相乘

        return x#返回经channel及spatial attention重标定以后的feature map


#定义基础eca+空间注意力卷积模块
class Base_eca_sp_conv(nn.Module):
    def __init__(self,in_ch,out_ch,kernel_size,stride,padding,groups):
        super(Base_eca_sp_conv, self).__init__()
        self.conv=nn.Sequential(
            nn.Conv1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False#使用BN层，bias不起作用
            ),
            nn.BatchNorm1d(out_ch),#track_running_stats=False),#实际测试去掉BN层以后，收敛速度大幅下降
            nn.LeakyReLU(inplace=True),
            #nn.MaxPool1d(3)
            nn.MaxPool1d(3)

        )
        self.channel = ECA_SP_Layer(out_ch)

    def forward(self,x):
        y=self.conv(x)
        y=self.channel(y)
        return y



#定义基础ECA卷积模块
class Base_conv_dilated(nn.Module):
    def __init__(self,in_ch,out_ch,kernel_size,stride,padding,dilation):
        super(Base_conv_dilated, self).__init__()
        self.conv=nn.Sequential(
            nn.Conv1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False#使用BN层，bias不起作用
            ),
            nn.BatchNorm1d(out_ch),#实际测试去掉BN层以后，收敛速度大幅下降
            nn.LeakyReLU(inplace=True),
            #nn.MaxPool1d(3)
        )

    def forward(self,x):
        y=self.conv(x)
        return y


#定义 (无池化)基础eca+空间注意力卷积模块
class Base_eca_sp_conv_nonepool(nn.Module):
    def __init__(self,in_ch,out_ch,kernel_size,stride,padding,groups):
        super(Base_eca_sp_conv_nonepool, self).__init__()
        self.conv=nn.Sequential(
            nn.Conv1d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False#使用BN层，bias不起作用
            ),
            nn.BatchNorm1d(out_ch),#track_running_stats=False),#实际测试去掉BN层以后，收敛速度大幅下降
            nn.LeakyReLU(inplace=True),
            #nn.MaxPool1d(3)
            #nn.MaxPool1d(2)

        )
        self.channel = ECA_SP_Layer(out_ch)
    def forward(self,x):
        y=self.conv(x)
        y= self.channel(y)
        return y
#通道重排列
def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    batch_size, num_channels,  width = x.size()
    channels_per_group = num_channels // groups

    # reshape
    # [batch_size, num_channels, height, width] -> [batch_size, groups, channels_per_group, height, width]
    x = x.view(batch_size, groups, channels_per_group,  width)

    x = torch.transpose(x, 1, 2).contiguous()

    # flatten
    x = x.view(batch_size, -1,  width)

    return x
#添加空洞卷积模块，进行特征提取以后的特征融合
class cnn_new(nn.Module):
    def __init__(self):
        super(cnn_new, self).__init__()#继承nn.Module中的代码
        self.conv1 = Base_eca_sp_conv(1,64,3,1,1,1)
        self.conv2 = Base_eca_sp_conv(64,128,3,1,1,64)
        self.conv3 = Base_eca_sp_conv(128,128,3,1,1,64)
        self.conv4 = Base_eca_sp_conv(128,128,3,1,1,64)
        self.conv5 = Base_eca_sp_conv_nonepool(128,128,3,1,1,64)

        self.dropout = nn.Dropout(p=0.5)

        self.dila_conv1 = Base_conv_dilated(128,32,3,1,1,1)
        self.dila_conv2 = Base_conv_dilated(32,64,3,1,2,2)
        self.dila_conv3 = Base_conv_dilated(64,128,3,1,4,4)

        self.out = nn.Linear(128, 5)
        #self.feas = []



    def forward(self, x):
        x = self.conv1(x)#input [bz,channel,feature][bz,1,3000]
        x = self.conv2(x)
        x = channel_shuffle(x, 32)
        x = self.conv3(x)
        x = channel_shuffle(x, 64)
        x = self.conv4(x)
        x = channel_shuffle(x, 64)
        x = self.conv5(x)#output[bz,128,37]

        x=self.dropout(x)

        x = self.dila_conv1(x)
        x = self.dila_conv2(x)
        x = self.dila_conv3(x)

        #self.feas.append(x)

        x = functional.adaptive_avg_pool1d(x, 1)#全局平均池化层
        x = x.view(x.shape[0], -1)#通过view函数将张量x变成batchsize行，4* 4* 512列，-1表示自动计算列数

        x = self.out(x)
        return x