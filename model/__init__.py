"""One registry for model construction, target selection and input alignment."""

from .variants import Policy, CORE, SWEEP, window

BASELINES = ("RGB-LSTM", "Flow-LSTM", "3D-CNN", "CfC", "ViT-LSTM")
MAIN = ("Full",) + BASELINES
ABLATIONS = CORE[1:] + SWEEP
ALL = MAIN + ABLATIONS + ("DirectMotor",)
GROUPS = {
    "main": MAIN,
    "ablation": CORE + SWEEP,
    "control": ("Full", "DirectMotor"),
    "all": ALL,
}


def first_frame(name):
    return 7 if name.startswith("Window") else 5


def label(name):
    return "motor_commands" if name == "DirectMotor" else "joystick_commands_local"


class DirectMotor(Policy):
    """Same four-output DSCA topology, separately trained on raw motor targets."""

    def __init__(self):
        super().__init__("Full")


def build(name):
    if name == "DirectMotor":
        return DirectMotor()
    if name in CORE + SWEEP:
        return Policy(name)
    if name == "RGB-LSTM":
        from .rgb_lstm import LSTMDroneModel as Net
    elif name == "Flow-LSTM":
        from .flow_lstm import SingleStreamFlowLSTMDroneModel as Net
    elif name == "3D-CNN":
        from .cnn3d import DeepConv3DDroneModel as Net
    elif name == "CfC":
        from .cfc import CFCDroneModel as Net
    elif name == "ViT-LSTM":
        from .vit_lstm import ViTLSTMDroneModel as Net
    else:
        raise KeyError(name)
    return Net(sequence_length=5, image_size=(240, 320))
