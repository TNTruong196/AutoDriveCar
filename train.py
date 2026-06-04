import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import DrivingDataSet
from model import AutoDrive
from sklearn.model_selection import train_test_split

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data_dir = 'data'
BATCH_SIZE = 8
NUM_WORKERS = 2
PIN_MEMORY = True
def main():
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    data_df = pd.read_csv(f'{data_dir}/driving_log.csv', names=columns)

    zero_steering = data_df[data_df['steering'] == 0]
    non_zero_steering = data_df[data_df['steering'] != 0]

    zero_steering = zero_steering.sample(n=min(1000, len(zero_steering)), random_state=42)
    data_df = pd.concat([zero_steering, non_zero_steering]).reset_index(drop=True)

    train_df, val_df = train_test_split(data_df, test_size=0.2, train_size=0.8, random_state=42)
    train_dataset = DrivingDataSet(train_df, data_dir, is_training=True)
    val_dataset = DrivingDataSet(val_df, data_dir, is_training=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    model = AutoDrive().to(device)
    criterion = nn.MSELoss()
   
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    scaler = torch.cuda.amp.GradScaler()

    epochs = 10
    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        total_train = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * inputs.size(0)
            total_train += inputs.size(0)

        model.eval()
        val_loss = 0.0
        total_val = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).unsqueeze(1)
                with torch.cuda.amp.autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                total_val += inputs.size(0)

        train_loss /= total_train
        val_loss /= total_val

        print(f'epoch{epoch+1}/{epochs} - train loss: {train_loss:.4f} - valid loss: {val_loss:.4f}')
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'models/best_model.pth')
            print('completed saving best model')


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()