import torch
import torch.nn as nn
import torch.nn.functional as F

class ModifiableLeNet(nn.Module):
    """
    A CNN inspired by LeNet-5, designed to test architectural choices as required by the rubric.
    """
    def __init__(self, use_1x1_conv=False, pool_type='max', conv_stride=1, conv_padding=0):
        super().__init__()
        self.use_1x1_conv = use_1x1_conv
        self.pool_type = pool_type
        
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, 
                               stride=conv_stride, padding=conv_padding)
        
        if self.use_1x1_conv:
            self.conv1x1 = nn.Conv2d(in_channels=6, out_channels=6, kernel_size=1)
            
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        
        
        self.fc1 = nn.Linear(16 * 4 * 4, 120) 
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10) 

    def forward(self, x):
        x = F.relu(self.conv1(x))
        if self.use_1x1_conv:
            x = F.relu(self.conv1x1(x))
            
        if self.pool_type == 'max':
            x = F.max_pool2d(x, kernel_size=2, stride=2)
        elif self.pool_type == 'avg':
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
            
        x = F.relu(self.conv2(x))
        
        if self.pool_type == 'max':
            x = F.max_pool2d(x, kernel_size=2, stride=2)
        elif self.pool_type == 'avg':
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
            
        x = x.view(x.size(0), -1) 
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x