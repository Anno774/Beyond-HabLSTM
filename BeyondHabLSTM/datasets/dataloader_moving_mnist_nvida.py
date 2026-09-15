# -- coding: utf-8 --
import cv2
import numpy as np
import os
import pandas as pd
import torch
import torch.utils.data as data
from torch.utils.data import DataLoader


def load_seq_file(root, n_in, n_out, split):
    """Load the list file containing sequence start times."""
    if split == 'train':
        file_name = f'train_set_{n_in}_{n_out}.npy'
    elif split == 'valid':
        file_name = f'valid_seq_{n_in}_{n_out}.npy'
    elif split == 'test':
        file_name = f'test_set_{n_in}_{n_out}.npy'
    else:
        raise ValueError(f'Unsupported split: {split}')
    path = os.path.join(root, file_name)

    print(f"Loading sequence index file: {path}")
    ndvi_list = np.load(path)
    ndvi_list = ndvi_list.tolist()
    return ndvi_list


class BlueAlgaeDataset(data.Dataset):
    """Blue algae NDVI spatiotemporal sequence dataset."""
    def __init__(
        self,
        root,
        split='train',
        n_frames_input=6,
        n_frames_output=6,
        predict_ndvi_only=True,
        input_ndvi_only=False,
    ):
        super(BlueAlgaeDataset, self).__init__()

        self.root = root
        self.split = split
        self.n_frames_input = n_frames_input
        self.n_frames_output = n_frames_output
        self.predict_ndvi_only = predict_ndvi_only
        self.input_ndvi_only = input_ndvi_only
        if self.input_ndvi_only and not self.predict_ndvi_only:
            raise ValueError("input_ndvi_only=True requires predict_ndvi_only=True.")
        # Metrics expect mean/std for de-normalization; NDVI is already in [0, 1].
        self.mean = np.array([0.0], dtype=np.float32)
        self.std = np.array([1.0], dtype=np.float32)

        # Load the sequence start-time list.
        self.ndvi_list = load_seq_file(root, n_frames_input, n_frames_output, split)
        print(f"{split} set len: {len(self.ndvi_list)}")

        self.length = len(self.ndvi_list)

    def __getitem__(self, idx):
        length = self.n_frames_input + self.n_frames_output
        start_name = self.ndvi_list[idx]

        # Parse the start time.
        start_date = f'2019-{start_name[4:6]}-{start_name[6:8]} {start_name[9:11]}:{start_name[11:13]}'
        ge_date = pd.date_range(start=start_date, freq='10min', periods=length)

        x = []
        for date in ge_date:
            str_date = str(date)
            file_date = f'NDVI{str_date[5:7]}{str_date[8:10]}_{str_date[11:13]}{str_date[14:16]}.png'
            ndvi_path = os.path.join(self.root, 'NDVI_5_9', file_date)
            temp_path = os.path.join(self.root, 'Temperature', file_date)
            wind_u_path = os.path.join(self.root, 'WindU', file_date)
            wind_v_path = os.path.join(self.root, 'WindV', file_date)

            paths = (ndvi_path,) if self.input_ndvi_only else (ndvi_path, temp_path, wind_u_path, wind_v_path)
            for path in paths:
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"File does not exist: {path}")

            ndvi = cv2.imread(ndvi_path, cv2.IMREAD_GRAYSCALE)
            ndvi = cv2.resize(ndvi, (64, 64))

            if self.input_ndvi_only:
                frame = np.stack([ndvi], axis=0)
            else:
                temp = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
                wind_u = cv2.imread(wind_u_path, cv2.IMREAD_GRAYSCALE)
                wind_v = cv2.imread(wind_v_path, cv2.IMREAD_GRAYSCALE)

                temp = cv2.resize(temp, (64, 64))
                wind_u = cv2.resize(wind_u, (64, 64))
                wind_v = cv2.resize(wind_v, (64, 64))

                frame = np.stack([ndvi, temp, wind_u, wind_v], axis=0)
            x.append(frame)

        # [T, C, H, W] with values in [0, 1]. C=1 for NDVI-only input, otherwise C=4.
        x = np.array(x, dtype=np.float32) / 255.0
        x = torch.from_numpy(x)

        # Split input and target sequences.
        input_frames = x[:self.n_frames_input]
        if self.predict_ndvi_only:
            target_frames = x[self.n_frames_input:, :1]
        else:
            target_frames = x[self.n_frames_input:]

        return input_frames, target_frames

    def __len__(self):
        return self.length


def get_training_batch(loader):
    """Read batches in a loop."""
    while True:
        for sequence in loader:
            yield sequence


if __name__ == '__main__':
    train_data = BlueAlgaeDataset('/workspace/raid1/work_twh/BeyondHabLSTM/data/blue_algae/', split='train')
    train_loader = DataLoader(
        train_data,
        num_workers=0,
        batch_size=16,
        shuffle=True,
        drop_last=True,
        pin_memory=True
    )

    for i, (x_in, x_out) in enumerate(train_loader):
        print(f"Input sequence shape: {x_in.shape}, target sequence shape: {x_out.shape}")
        break
