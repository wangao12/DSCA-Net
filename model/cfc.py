"""Extracted from inference_sine_CfC_v6.py."""

import torch
from torch import nn
from .torch_cfc import Cfc

BACKEND = "torch_cfc"


class CFCDroneModel(nn.Module):
    """基于CFC和CNN的无人机模仿学习模型"""

    def __init__(
        self,
        sequence_length,
        joystick_command_dim=4,
        image_size=(240, 320),
        cfc_hidden_size=256,
    ):
        super(CFCDroneModel, self).__init__()
        self.sequence_length = sequence_length

        # 图像处理CNN部分
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),  # (16, 120, 160)
            nn.ReLU(),
            nn.MaxPool2d(2),  # (16, 60, 80)
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # (32, 30, 40)
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # (64, 4, 4)
            nn.Flatten(),  # 输出维度: 64*4*4 = 1024
        )

        # 计算CNN输出特征维度
        with torch.no_grad():
            dummy = torch.zeros(1, 3, *image_size)
            cnn_out_dim = self.image_encoder(dummy).shape[1]  # 1024

        self.hidden_size = cfc_hidden_size
        self.cfc = Cfc(
            in_features=cnn_out_dim,
            hidden_size=cfc_hidden_size,
            out_feature=joystick_command_dim,
            hparams=dict(
                backbone_activation="silu",
                backbone_layers=1,
                backbone_units=64,
                no_gate=False,
                minimal=False,
                init=1.0,
            ),
            return_sequences=False,
            use_mixed=False,
            use_ltc=False,
        )

    def forward(self, images, timespans=None):
        b, t = images.shape[:2]
        features = self.image_encoder(images.flatten(0, 1)).reshape(b, t, -1)
        if timespans is None:
            timespans = features.new_ones(b, t, 1)
        return self.cfc(features, timespans=timespans)
