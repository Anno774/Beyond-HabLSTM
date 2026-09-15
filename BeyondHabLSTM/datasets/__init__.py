# Copyright (c) CAIRI AI Lab. All rights reserved

from .dataloader import load_data
from .dataset_constant import dataset_parameters


def __getattr__(name):
    if name == 'BlueAlgaeDataset':
        from .dataloader_moving_mnist_nvida import BlueAlgaeDataset
        return BlueAlgaeDataset
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = [
    'BlueAlgaeDataset', 'load_data', 'dataset_parameters'
]
