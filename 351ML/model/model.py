import torch
import torch.nn as nn
import torch.nn.functional as F
from base import BaseModel

#Input: STFT data
#Output: Classification of current note 
class MidiModelBasic(BaseModel):
    def __init__(self):
        super().__init__()
        #input: (B * T, C, H, W) = (BatchSize*100, 1, 1025, 7)
        # self.cnn = nn.Sequential(
        #     nn.Conv2d(1, 10, kernel_size=5, padding=2),
        #     nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=(2,1)),
        #     nn.Conv2d(10, 20, kernel_size=5, padding=2),
        #     nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=(2,1)),
        #     nn.Flatten(),
        #     nn.Linear(20 * 256 * 7, 50),
        #     nn.ReLU(),
        #     nn.Linear(50, 129)
        # )
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(5, 3), padding=(2, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.Conv2d(32, 64, kernel_size=(5, 3), padding=(2, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 128 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 129)
        )

    

    def forward(self, x):
        #Batch, Time, Channels, Height (Frequency bins), Width (Time frames)
        B, T, C, H, W = x.shape
        x = torch.reshape(x, (B * T, C, H, W))
        x = self.cnn(x)
        return F.log_softmax(x, dim=1)


class MidiModelCNNLSTM(BaseModel):
    """Classify each window with three steps of lookahead.

    The final three windows of each input sequence have no predictions.
    """

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=(5, 3), padding=(2, 1), bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=(2, 1)),
        
                    nn.Conv2d(32, 64, kernel_size=(5, 3), padding=(2, 1), bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=(2, 1)),
        
                    nn.Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=(2, 1)),
                    nn.AdaptiveAvgPool2d((16, 7)),

                    nn.Flatten(),
                    nn.Dropout(0.3),
                    nn.Linear(64 * 16 * 7, 512),
                    nn.ReLU(inplace=True),
                )
        self.lstm = nn.LSTM(input_size=512, hidden_size=256, batch_first=True)
        self.classifier = nn.Linear(256, 129)

    def forward(self, x):
        batch, time, channels, height, width = x.shape
        x = x.reshape(batch * time, channels, height, width)
        x = self.cnn(x)
        x = x.reshape(batch, time, -1)
        x, _ = self.lstm(x)
        x = self.classifier(x[:, 3:, :]).reshape(batch * (time - 3), -1)
        return F.log_softmax(x, dim=1)
