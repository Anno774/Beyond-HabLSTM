import importlib.util
import os

import torch
import torch.nn as nn


def _load_external_mad():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    mad_path = os.path.join(repo_root, "KBS-MAD", "mad_model.py")
    if not os.path.isfile(mad_path):
        raise FileNotFoundError(f"KBS-MAD mad_model.py not found: {mad_path}")

    spec = importlib.util.spec_from_file_location("kbs_mad_external", mad_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Ensure relative imports in KBS-MAD work.
    import sys
    mad_dir = os.path.dirname(mad_path)
    if mad_dir not in sys.path:
        sys.path.insert(0, mad_dir)
    spec.loader.exec_module(module)
    return module.Mad


class KBS_MAD_Model(nn.Module):
    """Wrapper to integrate external KBS-MAD into the BeyondHabLSTM pipeline."""

    def __init__(self, in_shape, scaling_coeff=0.1, **kwargs):
        super().__init__()
        t, c, h, w = in_shape
        Mad = _load_external_mad()
        # Keep external model interface intact.
        self.model = Mad(
            shape_in_reconstruction=(t, c, h, w),
            shape_in_prediction=(1, t, c, h, w),
            scaling_coeff=float(scaling_coeff),
        )

    def forward(self, x):
        # x: [B, T, C, H, W]
        return self.model(x)
