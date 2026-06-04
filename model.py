import torch
import torch.nn as nn

class AutoDrive(nn.Module):
    def __init__(self):
        super(AutoDrive,self).__init__()

        self.conv_layers=nn.Sequential(
            nn.Conv2d(3,24,5,stride=2),
            nn.ELU(),
            nn.Conv2d(24,36,5,stride=2),
            nn.ELU(),
            nn.Conv2d(36,48,5,stride=2),
            nn.ELU(),
            nn.Conv2d(48,64,3),
            nn.ELU(),
            nn.Conv2d(64,64,3),
            nn.ELU(),
            nn.Dropout(0.5)
        )
        self.flatten = nn.Flatten()

        self.fc_layers = nn.Sequential(
            nn.Linear(1152,100),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(100,50),
            nn.ELU(),
            nn.Linear(50,10),
            nn.ELU(),
            nn.Linear(10,1)
        )
    
    def forward(self,x):
        x=self.conv_layers(x)
        x=self.flatten(x)
        x=self.fc_layers(x)
        return x