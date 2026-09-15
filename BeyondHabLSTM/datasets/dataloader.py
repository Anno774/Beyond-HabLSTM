def load_data(dataname, batch_size, val_batch_size, num_workers, data_root, **kwargs):
    pre_seq_length = kwargs.get('pre_seq_length', 10)
    aft_seq_length = kwargs.get('aft_seq_length', 10)

    if dataname == 'mmnist':
        try:
            from .dataloader_moving_mnist import load_data as load_mmnist_data
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                'The mmnist dataset is enabled, but dataloader_moving_mnist.py is missing.'
            ) from exc
        return load_mmnist_data(batch_size, val_batch_size, data_root, num_workers,
                                pre_seq_length, aft_seq_length)

    if dataname == 'blue_algae':
        import torch
        from .dataloader_moving_mnist_nvida import BlueAlgaeDataset
        predict_ndvi_only = kwargs.get('predict_ndvi_only', True)
        input_ndvi_only = kwargs.get('input_ndvi_only', False)
        train_data = BlueAlgaeDataset(
            data_root, split='train',
            predict_ndvi_only=predict_ndvi_only,
            input_ndvi_only=input_ndvi_only)
        valid_data = BlueAlgaeDataset(
            data_root, split='valid',
            predict_ndvi_only=predict_ndvi_only,
            input_ndvi_only=input_ndvi_only)
        test_data = BlueAlgaeDataset(
            data_root, split='test',
            predict_ndvi_only=predict_ndvi_only,
            input_ndvi_only=input_ndvi_only)
        train_loader = torch.utils.data.DataLoader(
            train_data, batch_size=batch_size, shuffle=True,
            pin_memory=True, drop_last=True, num_workers=num_workers)
        valid_loader = torch.utils.data.DataLoader(
            valid_data, batch_size=val_batch_size, shuffle=False,
            pin_memory=True, drop_last=True, num_workers=num_workers)
        test_loader = torch.utils.data.DataLoader(
            test_data, batch_size=val_batch_size, shuffle=False,
            pin_memory=True, drop_last=True, num_workers=num_workers)
        return train_loader, valid_loader, test_loader

    raise ValueError(f'Dataname {dataname} is unsupported. Supported datasets: mmnist, blue_algae')
