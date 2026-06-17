import torch
from torch import nn
import torch.nn.functional as F

def create_sequential_mlp(input_features, hidden_size, num_classes):
    """
    Builds an MLP using nn.Sequential. 
    This approach is rigid but excellent for simple, straight-through architectures.
    """
    model = nn.Sequential(
        nn.Linear(input_features, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size // 2), 
        nn.ReLU(),
        nn.Linear(hidden_size // 2, num_classes)
    )
    return model



class CustomMLP(nn.Module):
    """
    Builds an MLP by inheriting from nn.Module.
    This is the industry standard approach as it allows for complex forward passes,
    branching, and custom debugging within the network.
    """
    def __init__(self, input_features, hidden_size, num_classes):
        super().__init__() 
        
        self.layer1 = nn.Linear(input_features, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size // 2)
        self.output_layer = nn.Linear(hidden_size // 2, num_classes)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Defines how the data flows through the network.
        """
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.output_layer(x) 
        return x