import torch.nn as nn

cnn_bn_dropout_model = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3, padding=1), # 32x32x32
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.Conv2d(32, 32, kernel_size=3, padding=1), # 32x32x32
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.MaxPool2d(2), # 32x16x16

    nn.Conv2d(32, 64, kernel_size=3, padding=1), # 64x16x16
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Conv2d(64, 64, kernel_size=3, padding=1), # 64x16x16
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.MaxPool2d(2), # 64x8x8

    nn.Conv2d(64, 128, kernel_size=3, padding=1), # 128x8x8
    nn.BatchNorm2d(128),
    nn.ReLU(),
    nn.Conv2d(128, 128, kernel_size=3, padding=1), # 128x8x8
    nn.BatchNorm2d(128),
    nn.ReLU(),
    nn.MaxPool2d(2), # 128x4x4

    nn.Flatten(), # 2048
    nn.Dropout(0.3),
    nn.Linear(2048, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
)