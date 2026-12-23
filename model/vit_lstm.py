"""Extracted from inference_sine_VITLSTM_2.py."""

import torch
from torch import nn
from torchvision.models import vit_b_32


class VisionTransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = vit_b_32(weights=None)
        self.vit.heads = nn.Identity()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def forward(self, x):
        # x: (B, C, H, W)
        x = torch.nn.functional.interpolate(
            x, size=(224, 224), mode="bilinear", align_corners=False
        )
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        return self.vit(x)


class ViTLSTMDroneModel(nn.Module):
    """基于 Vision Transformer 和 LSTM 的无人机模仿学习模型"""

    def __init__(
        self, sequence_length=5, joystick_command_dim=4, image_size=(240, 320)
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.vision_encoder = VisionTransformerEncoder()
        vision_feature_dim = 768

        self.vision_lstm = nn.LSTM(
            vision_feature_dim,
            256,
            batch_first=True,
            num_layers=3,
            dropout=0.3,
            bidirectional=True,
        )

        self.lstm_output_layer = nn.Sequential(
            nn.Linear(256 * 2, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        self.temporal_processor = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

        self.joystick_command_predictor = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, joystick_command_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def forward(self, images):
        batch_size, seq_len = images.shape[0], images.shape[1]
        images_flat = images.reshape(batch_size * seq_len, *images.shape[2:])
        vision_features = self.vision_encoder(images_flat)
        vision_features = vision_features.reshape(batch_size, seq_len, -1)

        lstm_out, _ = self.vision_lstm(vision_features)
        lstm_last = lstm_out[:, -1, :]

        lstm_processed = self.lstm_output_layer(lstm_last)
        temporal_features = self.temporal_processor(lstm_processed)
        joystick_command = self.joystick_command_predictor(temporal_features)

        return joystick_command
