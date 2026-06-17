import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader

def get_wine_dataloaders(filepath, batch_size=64):
    """
    Loads, cleans, normalizes, and batches the Wine Quality dataset.
    Pushes all tensors to the available device to optimize training speed.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Data pipeline utilizing device: {device}")

    try:
        df = pd.read_csv(filepath, sep=';')
    except FileNotFoundError:
        raise FileNotFoundError(f"Could not find {filepath}. Ensure it is in the data/raw/ folder.")

    X = df.drop('quality', axis=1).values
    y = df['quality'].values

    y = y - y.min()

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long).to(device)

    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long).to(device)

    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long).to(device)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    input_features = X_train.shape[1]
    num_classes = len(set(y))
    
    return train_loader, val_loader, test_loader, input_features, num_classes