"""Extracted from inference_sine_3DCNN_v6.py."""

import torch
from torch import nn


class DeepConv3DDroneModel(nn.Module):
    """更深更宽的3D卷积无人机模型，参数量约6M"""

    def __init__(
        self, sequence_length=5, joystick_command_dim=4, image_size=(240, 320)
    ):
        super(DeepConv3DDroneModel, self).__init__()
        self.sequence_length = sequence_length

        # 卷积层结构
        self.conv3d_layers = nn.Sequential(
            # 第1层：3 -> 32，时间核3，空间核5x5，时间步长1，空间步长2（下采样）
            nn.Conv3d(
                3, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),  # 空间尺寸: 120x160
            # 第2层：32 -> 64，3x3x3卷积
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),  # 空间尺寸: 60x80
            # 第3层：64 -> 128，3x3x3卷积
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),  # 空间尺寸: 30x40
            # 第4层：128 -> 256，3x3x3卷积
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 4, 4)),  # 强制输出深度1，空间4x4
        )

        # 全连接层（更宽）
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 1 * 4 * 4, 1024),  # 256*16 = 4096 -> 1024
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, joystick_command_dim),
        )

        self._init_weights()

    def _init_weights(self):
        """权重初始化（与原始代码相同）"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, images):
        """
        images: [batch_size, sequence_length, channels, height, width]
        """
        x = images.permute(0, 2, 1, 3, 4)  # (b, c, seq, h, w)
        x = self.conv3d_layers(x)  # (b, 256, 1, 4, 4)
        out = self.fc(x)  # (b, joystick_command_dim)
        return out
