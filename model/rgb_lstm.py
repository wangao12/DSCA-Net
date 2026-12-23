"""Extracted from inference_sine_LSTMC_v6_NA.py."""

import torch
from torch import nn


class LSTMDroneModel(nn.Module):
    """基于LSTM和CNN的无人机模仿学习模型 - 只使用图像输入，无注意力机制"""

    def __init__(
        self, sequence_length=5, joystick_command_dim=4, image_size=(240, 320)
    ):
        super(LSTMDroneModel, self).__init__()
        self.sequence_length = sequence_length

        # 图像处理CNN部分
        self.image_encoder = nn.Sequential(
            nn.Conv2d(
                3, 16, kernel_size=5, stride=2, padding=2
            ),  # 输出: (16, 120, 160)
            nn.ReLU(),
            nn.MaxPool2d(2),  # 输出: (16, 60, 80)
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 输出: (32, 30, 40)
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # 输出: (64, 4, 4)
            nn.Flatten(),  # 展平为 (batch_size * seq_len, 64*4*4)
        )

        # LSTM处理图像特征序列
        self.img_lstm = nn.LSTM(
            64 * 4 * 4, 256, batch_first=True, num_layers=2, dropout=0.3
        )

        # 输出层 - 输出四维手柄命令 [v_x_local, v_y_local, v_z, yaw_rate]
        self.joystick_command_predictor = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, joystick_command_dim),
        )

        # 初始化参数
        self._init_weights()

    def _init_weights(self):
        """使用Xavier初始化权重"""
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

    def forward(self, images):
        batch_size, seq_len = images.shape[0], images.shape[1]

        # 处理图像序列
        images_flat = images.reshape(batch_size * seq_len, *images.shape[2:])

        # CNN处理图像
        img_features = self.image_encoder(images_flat)
        img_features = img_features.reshape(batch_size, seq_len, -1)

        # LSTM处理图像特征序列
        img_lstm_out, _ = self.img_lstm(img_features)  # [batch_size, seq_len, 256]

        # 移除注意力机制，改为对所有时间步求平均
        attended_features = torch.mean(img_lstm_out, dim=1)  # [batch_size, 256]

        # 预测手柄命令
        joystick_command = self.joystick_command_predictor(attended_features)

        return joystick_command
