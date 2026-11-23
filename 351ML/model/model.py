import torch
import torch.nn as nn
import torch.nn.functional as F
from base import BaseModel

#TODO: delete this model later
class MnistModel(BaseModel):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, num_classes)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

#Input: STFT data
#Output: Classification of current note 
class MidiModelBasic(BaseModel):
    def __init__(self):
        super().__init__()
        #input: (B * T, C, H, W) = (BatchSize*100, 1, 1025, 7)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 10, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1)),
            nn.Conv2d(10, 20, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1)),
            nn.Flatten(),
            nn.Linear(20 * 256 * 7, 50),
            nn.ReLU(),
            nn.Linear(50, 129)
        )

    

    def forward(self, x):
        #Batch, Time, Channels, Height (Frequency bins), Width (Time frames)
        B, T, C, H, W = x.shape
        x = torch.reshape(x, (B * T, C, H, W))
        x = self.cnn(x)
        return F.log_softmax(x, dim=1)
