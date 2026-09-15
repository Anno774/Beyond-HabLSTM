import os
import sys
import torch.nn as nn
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VMRNN_ROOT = os.path.join(ROOT, "VMRNN")
if VMRNN_ROOT not in sys.path:
    sys.path.insert(0, VMRNN_ROOT)

from openstl.models.VMRNN_model import VMRNN_D_Model, VMRNN_B_Model


class VMRNN_Model(nn.Module):
    def __init__(self, in_shape, **kwargs):
        super().__init__()

        variant = str(kwargs.get("vmrnn_variant", "D")).upper()
        cls = VMRNN_D_Model if variant == "D" else VMRNN_B_Model

        cfg = kwargs.get("configs", None)
        if cfg is None:
            cfg = SimpleNamespace(**kwargs)
        elif isinstance(cfg, dict):
            cfg = SimpleNamespace(**cfg)

        # openstl VMRNN internally reads attrs from configs
        cfg.in_shape = in_shape
        if not hasattr(cfg, "patch_size"):
            cfg.patch_size = kwargs.get("patch_size", 4)
        if not hasattr(cfg, "window_size"):
            cfg.window_size = kwargs.get("window_size", 8)
        if not hasattr(cfg, "embed_dim"):
            cfg.embed_dim = kwargs.get("embed_dim", 64)
        if not hasattr(cfg, "depth"):
            cfg.depth = kwargs.get("depth", 4)
        if not hasattr(cfg, "d_state"):
            cfg.d_state = kwargs.get("d_state", 16)
        if not hasattr(cfg, "mlp_ratio"):
            cfg.mlp_ratio = kwargs.get("mlp_ratio", 4.0)
        if not hasattr(cfg, "drop"):
            cfg.drop = kwargs.get("drop", 0.0)
        if not hasattr(cfg, "drop_path"):
            cfg.drop_path = kwargs.get("drop_path", 0.0)

        # IMPORTANT: do NOT pass in_shape=... here
        self.model = cls(
            depths_downsample=kwargs.get("depths_downsample", [2, 2]),
            depths_upsample=kwargs.get("depths_upsample", [2, 2]),
            num_heads=kwargs.get("num_heads", [4, 8]),
            configs=cfg,
        )

    def forward(self, x):
        # BeyondHabLSTM: [B, T, C, H, W] -> VMRNN: [B, T, H, W, C]
        x = x.permute(0, 1, 3, 4, 2).contiguous()

        y = self.model(x)

        # Some VMRNN variants return tuple/list, first element is prediction
        if isinstance(y, (tuple, list)):
            y = y[0]

        # Back to BeyondHabLSTM format: [B, T, C, H, W]
        if hasattr(y, "dim") and y.dim() == 5:
            y = y.permute(0, 1, 4, 2, 3).contiguous()

        return y

