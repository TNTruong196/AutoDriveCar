import os
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from utils import preprocess, random_flip, random_brightness

class DrivingDataSet(Dataset):
    def __init__(self, data_df, data_dir, is_training=True):
        self.data_df = data_df
        self.data_dir = os.path.join(data_dir, 'IMG')
        self.is_training = is_training

    def __len__(self):
        return len(self.data_df)
    
    def __getitem__(self, idx):     
        if self.is_training and np.random.rand() < 0.6:
            camera_idx = np.random.choice([0, 1, 2])
        else:
            camera_idx = 0
        image_path = str(self.data_df.iloc[idx, camera_idx]).strip()

        
        image_fname = os.path.basename(image_path)
        full_path = os.path.join(self.data_dir, image_fname)

        image = cv2.imread(full_path)
        image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

        steering_angle = float(self.data_df.iloc[idx,3])

        if camera_idx==1:
            steering_angle+=0.2
        elif camera_idx==2:
            steering_angle-=0.2

        if self.is_training:
            image = random_brightness(image)
            image, steering_angle = random_flip(image,steering_angle)
        image = preprocess(image)

        image = (image/127.5) - 1
        image = np.transpose(image, (2, 0, 1))

        return torch.tensor(image,dtype =torch.float32), torch.tensor(steering_angle, dtype=torch.float32) 