import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os

def train_cnn(model, train_loader, val_loader, epochs=10, lr=0.001):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_acc = 0.0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            # Push batch to GPU dynamically to save memory
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # Validation Phase
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        val_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {running_loss/len(train_loader):.4f} | Val Accuracy: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = model.state_dict().copy()

    # Save the best model
    os.makedirs('results/saved_models', exist_ok=True)
    save_path = 'results/saved_models/best_cnn.pth'
    torch.save(best_model_state, save_path)
    model.load_state_dict(best_model_state)
    
    return model, best_acc


def visualize_feature_maps(model, dataloader):
    """
    Passes a single image through the first convolutional layer 
    and plots the resulting feature maps.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    dataiter = iter(dataloader)
    images, labels = next(dataiter)
    
    single_image = images[0].unsqueeze(0).to(device) 

    with torch.no_grad():
        feature_maps = model.conv1(single_image)
        feature_maps = torch.relu(feature_maps)

    feature_maps = feature_maps.squeeze(0).cpu().numpy()
    num_maps = feature_maps.shape[0]
    
    fig, axes = plt.subplots(1, num_maps + 1, figsize=(15, 3))
    
    img_display = images[0].squeeze(0).numpy() # Just squeeze out the channel dimension
    img_display = (img_display * 0.5) + 0.5 
    axes[0].imshow(img_display, cmap='gray') # Explicitly tell matplotlib it is grayscale
    axes[0].set_title("Original")
    axes[0].axis('off')

    for i in range(num_maps):
        axes[i+1].imshow(feature_maps[i], cmap='viridis')
        axes[i+1].set_title(f"Filter {i+1}")
        axes[i+1].axis('off')

    plt.tight_layout()
    
    os.makedirs('results/figures', exist_ok=True)
    plt.savefig('results/figures/feature_maps.png')
    plt.show()
    print("Feature maps saved to results/figures/feature_maps.png")