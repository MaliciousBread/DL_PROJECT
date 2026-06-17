import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def get_fashion_mnist_dataloaders(batch_size=32):
    """
    Downloads and prepares the Fashion-MNIST dataset.
    Normalizes the single grayscale channel to the range [-1, 1].
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) 
    ])

    train_dataset = torchvision.datasets.FashionMNIST(root='../data/raw', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.FashionMNIST(root='../data/raw', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader