import torch
import torch.nn as nn
import torch.nn.functional as F

from Pyraformer.pyraformer.Layers import EncoderLayer, get_k_q, get_q_k


class NaivePyramidTemporal(nn.Module):
    """Pure PyTorch pyramidal temporal attention for short sequences.

    This avoids TVM and keeps explicit multi-scale temporal aggregation.
    """

    def __init__(self, seq_len, d_model, n_head=4, d_inner=None, dropout=0.1, window_size=2, n_layer=2):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.window_list = self._build_window_list(seq_len, window_size)
        self.all_sizes = self._build_all_sizes(seq_len, self.window_list)
        self.total_len = sum(self.all_sizes)
        self.register_buffer('attn_mask', self._build_mask(self.all_sizes, self.window_list), persistent=False)

        d_inner = d_inner or d_model * 4
        self.layers = nn.ModuleList([
            _SimpleTemporalBlock(
                d_model=d_model,
                n_head=n_head,
                d_inner=d_inner,
                dropout=dropout,
            ) for _ in range(n_layer)
        ])
        self.norm = nn.LayerNorm(d_model)

    def _build_window_list(self, seq_len, base_window):
        if isinstance(base_window, list):
            windows = [max(2, int(w)) for w in base_window]
        else:
            windows = [max(2, int(base_window))]
        # Extend to at most 3 pyramid reductions while valid.
        while len(windows) < 3:
            windows.append(windows[-1])
        valid = []
        cur = seq_len
        for w in windows:
            nxt = cur // w
            if nxt < 1:
                break
            valid.append(w)
            cur = nxt
            if cur <= 1:
                break
        return valid

    def _build_all_sizes(self, seq_len, windows):
        all_sizes = [seq_len]
        cur = seq_len
        for w in windows:
            cur = cur // w
            if cur < 1:
                break
            all_sizes.append(cur)
            if cur == 1:
                break
        return all_sizes

    def _build_mask(self, all_sizes, windows):
        # True means "masked" for torch attention API.
        total = sum(all_sizes)
        allow = torch.zeros(total, total, dtype=torch.bool)

        # Intra-scale local connections.
        inner = 1
        for lvl, size in enumerate(all_sizes):
            start = sum(all_sizes[:lvl])
            for i in range(size):
                gi = start + i
                left = max(0, i - inner)
                right = min(size, i + inner + 1)
                allow[gi, start + left:start + right] = True

        # Inter-scale parent-child connections.
        for lvl in range(1, len(all_sizes)):
            prev_size = all_sizes[lvl - 1]
            cur_size = all_sizes[lvl]
            prev_start = sum(all_sizes[:lvl - 1])
            cur_start = sum(all_sizes[:lvl])
            w = windows[lvl - 1]
            for i in range(cur_size):
                gi = cur_start + i
                left = i * w
                right = min((i + 1) * w, prev_size)
                if right > left:
                    allow[gi, prev_start + left:prev_start + right] = True
                    allow[prev_start + left:prev_start + right, gi] = True

        return ~allow

    def _pyramid_concat(self, x):
        # x: [B, T, C] -> [B, M, C]
        feats = [x]
        cur = x
        for w in self.window_list:
            # average pooling over temporal axis with safe right padding
            tlen = cur.size(1)
            if tlen < w:
                break
            cf = cur.transpose(1, 2)  # [B, C, T]
            rem = tlen % w
            if rem != 0:
                # Keep floor(T / w) behavior to match precomputed pyramid sizes.
                cf = cf[:, :, :tlen - rem]
                if cf.size(-1) < w:
                    break
            pooled = F.avg_pool1d(cf, kernel_size=w, stride=w)  # [B, C, T//w]
            cur = pooled.transpose(1, 2)
            feats.append(cur)
            if cur.size(1) <= 1:
                break
        return torch.cat(feats, dim=1)

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        if T != self.seq_len:
            raise ValueError(f'Pyraformer seq_len mismatch: expected {self.seq_len}, got {T}')
        tokens = x.mean(dim=(3, 4))  # [B, T, C]
        pyra_tokens = self._pyramid_concat(tokens)  # [B, M, C]

        out = pyra_tokens
        attn_mask = self.attn_mask.to(out.device)
        for layer in self.layers:
            out = layer(out, attn_mask)
        out = self.norm(out)

        out = out[:, :T, :].view(B, T, C, 1, 1)
        return x + out


class _SimpleTemporalBlock(nn.Module):
    """Torch-version-friendly temporal attention block."""

    def __init__(self, d_model, n_head, d_inner, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_head,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_inner, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask):
        # x: [B, M, C], attn_mask: [M, M] (True means masked)
        y = self.norm1(x)
        y = y.transpose(0, 1)  # [M, B, C]
        attn_out, _ = self.attn(y, y, y, attn_mask=attn_mask)
        attn_out = attn_out.transpose(0, 1)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class TemporalPyraformerMid(nn.Module):
    """Explicit temporal modeling with Pyraformer pyramidal attention.

    This module keeps the BeyondHabLSTM encoder/decoder intact and only models
    temporal dependencies on pooled spatial tokens.
    """

    def __init__(self, seq_len, d_model, n_head=4, d_k=None, d_v=None,
                 d_inner=None, dropout=0.1, window_size=4, stride=2, n_layer=2):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_k or max(1, d_model // n_head)
        self.d_v = d_v or self.d_k
        self.d_inner = d_inner or d_model * 4
        self.dropout = dropout
        self.window_size = window_size
        self.stride = stride
        self.use_tvm = self.seq_len >= 16
        self.use_naive_pyramid = not self.use_tvm
        self._mode_printed = False

        if self.use_naive_pyramid:
            self.naive = NaivePyramidTemporal(
                seq_len=self.seq_len,
                d_model=self.d_model,
                n_head=self.n_head,
                d_inner=self.d_inner,
                dropout=self.dropout,
                window_size=2,
                n_layer=n_layer,
            )
            self.layers = None
            self.norm = None
            self.register_buffer('q_k_mask', torch.empty(0), persistent=False)
            self.register_buffer('k_q_mask', torch.empty(0), persistent=False)
            return

        if self.use_tvm:
            # Build masks on CPU; move to device in forward if needed.
            q_k_mask = get_q_k(self.seq_len, self.window_size, self.stride, device='cpu')
            k_q_mask = self._safe_get_k_q(q_k_mask)
            self.register_buffer('q_k_mask', q_k_mask, persistent=False)
            self.register_buffer('k_q_mask', k_q_mask, persistent=False)
        else:
            self.register_buffer('q_k_mask', torch.empty(0), persistent=False)
            self.register_buffer('k_q_mask', torch.empty(0), persistent=False)

        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=self.d_model,
                d_inner=self.d_inner,
                n_head=self.n_head,
                d_k=self.d_k,
                d_v=self.d_v,
                dropout=self.dropout,
                normalize_before=False,
                use_tvm=self.use_tvm,
                q_k_mask=self.q_k_mask if self.use_tvm else None,
                k_q_mask=self.k_q_mask if self.use_tvm else None,
            )
            for _ in range(n_layer)
        ])

        self.norm = nn.LayerNorm(self.d_model)

    def _safe_get_k_q(self, q_k_mask):
        # Pyraformer helper can fail when no index is found; fall back to -1.
        k_q_mask = q_k_mask.clone()
        for i in range(len(q_k_mask)):
            for j in range(len(q_k_mask[0])):
                if q_k_mask[i, j] >= 0:
                    idx = torch.where(q_k_mask[q_k_mask[i, j]] == i)[0]
                    k_q_mask[i, j] = idx[0] if idx.numel() > 0 else -1
        return k_q_mask

    def _sync_masks(self, device):
        if not self.use_tvm:
            return
        if self.q_k_mask.device != device:
            self.q_k_mask = self.q_k_mask.to(device)
            self.k_q_mask = self.k_q_mask.to(device)
            for layer in self.layers:
                layer.slf_attn.q_k_mask = self.q_k_mask
                layer.slf_attn.k_q_mask = self.k_q_mask

    def forward(self, x):
        # x: [B, T, C, H, W]
        if not self._mode_printed:
            print(
                '[TemporalPyraformerMid] '
                f'use_naive_pyramid={self.use_naive_pyramid}, '
                f'use_tvm={self.use_tvm}, '
                f'seq_len={self.seq_len}'
            )
            self._mode_printed = True

        if self.use_naive_pyramid:
            return self.naive(x)

        B, T, C, H, W = x.shape
        if T != self.seq_len:
            raise ValueError(f'Pyraformer seq_len mismatch: expected {self.seq_len}, got {T}')

        self._sync_masks(x.device)
        tokens = x.mean(dim=(3, 4))  # [B, T, C]
        out = tokens
        for layer in self.layers:
            out, _ = layer(out)
        out = self.norm(out)
        out = out.view(B, T, C, 1, 1)
        return x + out
