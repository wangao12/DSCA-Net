"""Single-factor variants of the published architecture."""

import torch
from torch import nn
from .dual_stream import DualStreamLSTMDroneModel

CORE = ("Full", "NoMask", "NoCross", "JointLSTM", "NoGate", "UV")
SWEEP = ("Window3", "Window5", "Window7", "Heads2", "Heads4")


def window(name):
    return int(name[-1]) if name.startswith("Window") else 5


class Policy(DualStreamLSTMDroneModel):
    def __init__(self, name):
        super().__init__(sequence_length=window(name), fusion_method="attention")
        self.variant = name
        self.heads = int(name[-1]) if name.startswith("Heads") else 1
        if name == "NoGate":
            self.channel_gate = None
        if name == "NoCross":
            for stream in ("rgb", "flow"):
                for part in ("query", "key", "value"):
                    delattr(self.cross_attn, stream + "_" + part)
        if name == "JointLSTM":
            del self.rgb_lstm, self.flow_lstm
            self.joint = nn.LSTM(4096, 192, num_layers=2, dropout=0.3, batch_first=True)
            for key, p in self.joint.named_parameters():
                if "weight" in key:
                    nn.init.orthogonal_(p)
                else:
                    nn.init.zeros_(p)

    def encode(self, rgb, flow, mask):
        if self.variant == "UV":
            mag, sin, cos = flow.unbind(2)
            flow = torch.stack([mag * cos, mag * sin, torch.zeros_like(mag)], 2)
        if self.variant == "NoMask":
            mask = torch.ones_like(mask)
            mask[:, -1] = 0  # same padded slot as Full
        # Same encoder calls, including normalization updates, as the original model.
        a = self.rgb_encoder(rgb.flatten(0, 1), True)[1]
        b = self.flow_encoder(flow.flatten(0, 1), True)[1]
        return a, b, self.conf_downsample(mask.flatten(0, 1))

    def exchange(self, q, k, v):
        def split(x):
            return x.reshape(x.shape[0], self.heads, -1, 12)

        weights = (split(q).transpose(2, 3) @ split(k)).softmax(-1)
        context = (split(v) @ weights.transpose(2, 3)).reshape_as(v)
        return context, weights.mean(1)

    def decode(self, a, b, mask):
        block = self.cross_attn
        maps = None
        if self.variant != "NoCross":
            da, flow_keys = self.exchange(
                block.rgb_query(a), block.flow_key(b), block.flow_value(b)
            )
            db, rgb_keys = self.exchange(
                block.flow_query(b), block.rgb_key(a), block.rgb_value(a)
            )
            a, b = a + da, b + db
            maps = torch.stack([rgb_keys, flow_keys], 1)
        a = self.rgb_encoder.feature_compress(block.rgb_out(a))
        b = self.flow_encoder.feature_compress(block.flow_out(b) * mask)
        a, b = [x.reshape(-1, self.sequence_length, 2048) for x in (a, b)]
        if self.variant == "JointLSTM":
            z = self.joint(torch.cat([a, b], 2))[0][:, -1]
            r, f = z.split([128, 64], 1)
        else:
            r = self.rgb_lstm(a)[0][:, -1]
            f = self.flow_lstm(b)[0][:, -1]
        x = torch.cat([r, self.motion_enhancer(f)], 1)
        if self.channel_gate is not None:
            x = x * self.channel_gate(x)
        feature = self.fusion(x)
        return self.joystick_command_predictor(feature), feature, maps

    def forward(self, rgb, flow, mask):
        return self.decode(*self.encode(rgb, flow, mask))[0]


@torch.no_grad()
def check(name, device):
    model = Policy(name).to(device).eval()
    x = torch.rand(1, window(name), 3, 240, 320, device=device)
    w = torch.rand_like(x[:, :, :1])
    w[:, -1] = 0
    y = model(x, x, w)
    assert y.shape == (1, 4) and torch.isfinite(y).all()
    if name == "Full":
        ref = DualStreamLSTMDroneModel(fusion_method="attention").to(device).eval()
        ref.load_state_dict(model.state_dict())
        torch.testing.assert_close(y, ref(x, x, w), atol=1e-5, rtol=1e-4)
    counts = {
        k: sum(p.numel() for p in m.parameters() if p.requires_grad)
        for k, m in model.named_children()
    }
    return dict(
        variant=name,
        window=window(name),
        heads=0 if name == "NoCross" else model.heads,
        trainable=sum(counts.values()),
        frozen=0,
        by_module=counts,
    )
