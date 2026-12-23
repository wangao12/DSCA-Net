"""Extracted from inference_sine_LSTMOF_v6.py."""

import torch
from torch import nn


class CNNBlock(nn.Module):
    """标准卷积块：Conv + BN + ReLU + MaxPool"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


class EnhancedVisionEncoder(nn.Module):
    """增强视觉编码器 - 标准 CNN 架构（可指定输入通道数）"""

    def __init__(self, image_size=(240, 320), in_channels=3):
        super(EnhancedVisionEncoder, self).__init__()

        # 初始卷积层（5x5 stride=2）
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # 三个标准卷积块
        self.block1 = CNNBlock(32, 64)
        self.block2 = CNNBlock(64, 128)
        self.block3 = CNNBlock(128, 256)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((3, 4))  # 输出: 256, 3, 4

        self.feature_compress = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),  # 输出: 512, 2, 2
            nn.Flatten(),  # 输出: 2048
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.adaptive_pool(x)
        x = self.feature_compress(x)
        return x


class SingleStreamFlowLSTMDroneModel(nn.Module):
    """单流光流 LSTM 无人机模型"""

    def __init__(
        self, sequence_length=5, joystick_command_dim=4, image_size=(240, 320)
    ):
        super(SingleStreamFlowLSTMDroneModel, self).__init__()
        self.sequence_length = sequence_length

        # 光流编码器（输入 2 通道）
        self.flow_encoder = EnhancedVisionEncoder(image_size=image_size, in_channels=2)
        flow_feat_dim = 2048

        # 光流 LSTM
        self.flow_lstm = nn.LSTM(
            flow_feat_dim,
            128,
            batch_first=True,
            num_layers=2,
            dropout=0.3,
            bidirectional=False,
        )

        # 输出层
        self.joystick_command_predictor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, joystick_command_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def forward(self, flow):
        batch_size, seq_len = flow.shape[0], flow.shape[1]

        # 光流分支
        flow_flat = flow.reshape(batch_size * seq_len, *flow.shape[2:])
        flow_feat = self.flow_encoder(flow_flat)
        flow_feat = flow_feat.reshape(batch_size, seq_len, -1)
        flow_lstm_out, _ = self.flow_lstm(flow_feat)
        flow_last = flow_lstm_out[:, -1, :]  # (batch, 128)

        joystick_command = self.joystick_command_predictor(flow_last)
        return joystick_command
