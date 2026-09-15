# Copyright (c) CAIRI AI Lab. All rights reserved

from .convlstm import ConvLSTM
from .crevnet import CrevNet
from .e3dlstm import E3DLSTM
from .mau import MAU
from .mim import MIM
from .mad import MAD
from .hablstm import HabLSTM
from .phydnet import PhyDNet
from .predrnn import PredRNN
from .predrnnpp import PredRNNpp
from .predrnnv2 import PredRNNv2
from .beyondhablstm import BeyondHabLSTM
from .vmrnn import VMRNN

SimVP = BeyondHabLSTM

method_maps = {
    'convlstm': ConvLSTM,
    'crevnet': CrevNet,
    'e3dlstm': E3DLSTM,
    'mau': MAU,
    'mim': MIM,
    'mad': MAD,
    'hablstm': HabLSTM,
    'phydnet': PhyDNet,
    'predrnn': PredRNN,
    'predrnnpp': PredRNNpp,
    'predrnnv2': PredRNNv2,
    'simvp': BeyondHabLSTM,
    'beyondhablstm': BeyondHabLSTM,
    'vmrnn': VMRNN,
}

__all__ = [
    'method_maps', 'ConvLSTM', 'CrevNet', 'E3DLSTM', 'MAU', 'MIM', 'MAD', 'HabLSTM',
    'PredRNN', 'PredRNNpp', 'PredRNNv2', 'PhyDNet', 'BeyondHabLSTM', 'SimVP', 'VMRNN',
]
