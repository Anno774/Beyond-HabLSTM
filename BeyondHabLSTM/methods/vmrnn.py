import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from BeyondHabLSTM.models import VMRNN_Model
from .base_method import Base_method


class VMRNN(Base_method):
    def __init__(self, args, device, steps_per_epoch):
        Base_method.__init__(self, args, device, steps_per_epoch)
        self.model = VMRNN_Model(**self.config).to(self.device)
        self.model_optim, self.scheduler, self.by_epoch = self._init_optimizer(steps_per_epoch)
        self.criterion = nn.MSELoss()

    def _predict(self, x, steps):
        # x: [B, Tin, C, H, W]
        ctx = x
        preds = []
        for _ in range(steps):
            y = self.model(ctx)  # expected [B, T', C, H, W] or tuple/list
            if isinstance(y, (tuple, list)):
                y = y[0]
            next_frame = y[:, -1:]  # [B, 1, C, H, W]
            preds.append(next_frame)
            # sliding window: drop oldest, append newest prediction
            ctx = torch.cat([ctx[:, 1:], next_frame], dim=1)
        return torch.cat(preds, dim=1)  # [B, steps, C, H, W]

    def train_one_epoch(self, runner, train_loader, epoch, num_updates, loss_mean, **kwargs):
        self.model.train()
        if self.by_epoch:
            self.scheduler.step(epoch)
        pbar = tqdm(train_loader)

        for batch_x, batch_y in pbar:
            self.model_optim.zero_grad()
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

            pred_y = self._predict(batch_x, steps=batch_y.shape[1])
            loss = self.criterion(pred_y, batch_y)

            loss.backward()
            self.model_optim.step()

            if not self.by_epoch:
                self.scheduler.step()

            num_updates += 1
            loss_mean += loss.item()
            pbar.set_description(f"train loss: {loss.item():.4f}")

        return num_updates, loss_mean

    def vali_one_epoch(self, runner, vali_loader, **kwargs):
        self.model.eval()
        preds_lst, trues_lst, total_loss = [], [], []
        pbar = tqdm(vali_loader)

        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(pbar):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                pred_y = self._predict(batch_x, steps=batch_y.shape[1])
                loss = self.criterion(pred_y, batch_y)

                preds_lst.append(pred_y.detach().cpu().numpy())
                trues_lst.append(batch_y.detach().cpu().numpy())
                total_loss.append(loss.item())

                if i * batch_x.shape[0] > 1000:
                    break

        return np.concatenate(preds_lst, 0), np.concatenate(trues_lst, 0), float(np.mean(total_loss))

    def test_one_epoch(self, runner, test_loader, **kwargs):
        self.model.eval()
        inputs_lst, trues_lst, preds_lst = [], [], []

        with torch.no_grad():
            for batch_x, batch_y in tqdm(test_loader):
                batch_x_dev = batch_x.to(self.device)
                batch_y_dev = batch_y.to(self.device)

                pred_y = self._predict(batch_x_dev, steps=batch_y_dev.shape[1])

                inputs_lst.append(batch_x.detach().cpu().numpy())
                trues_lst.append(batch_y.detach().cpu().numpy())
                preds_lst.append(pred_y.detach().cpu().numpy())

        return np.concatenate(inputs_lst, 0), np.concatenate(trues_lst, 0), np.concatenate(preds_lst, 0)
