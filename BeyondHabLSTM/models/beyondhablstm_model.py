import torch
from torch import nn

from BeyondHabLSTM.modules import (ConvSC, ConvNeXtSubBlock, ConvMixerSubBlock, GASubBlock, gInception_ST,
                           HorNetSubBlock, MLPMixerSubBlock, MogaSubBlock, PoolFormerSubBlock,
                           SwinSubBlock, UniformerSubBlock, VANSubBlock, ViTSubBlock, VMambaSubBlock,
                           TemporalPyraformerMid)


class ExoCrossAttnFuse(nn.Module):
    """Inject exogenous variables into NDVI via lightweight cross attention.

    NDVI is treated as query and exogenous channels (e.g., Temp/WindU/WindV)
    are treated as key/value at each pixel independently.
    """

    def __init__(self, exo_channels=3, attn_dim=16, dropout=0.0):
        super().__init__()
        self.exo_channels = exo_channels
        self.attn_dim = attn_dim

        self.q_proj = nn.Linear(1, attn_dim)
        self.k_proj = nn.Linear(1, attn_dim)
        self.v_proj = nn.Linear(1, attn_dim)
        self.out_proj = nn.Linear(attn_dim, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        # x: [B, T, C, H, W], channel 0 is NDVI, channels 1.. are exogenous.
        if x.shape[2] < 1 + self.exo_channels:
            return x

        ndvi = x[:, :, 0:1]  # [B, T, 1, H, W]
        exo = x[:, :, 1:1 + self.exo_channels]  # [B, T, Ce, H, W]

        # Flatten per-pixel tokens: N = B * T * H * W
        B, T, _, H, W = ndvi.shape
        N = B * T * H * W
        q = ndvi.permute(0, 1, 3, 4, 2).contiguous().view(N, 1)  # [N, 1]
        exo_seq = exo.permute(0, 1, 3, 4, 2).contiguous().view(N, self.exo_channels, 1)  # [N, Ce, 1]

        q = self.q_proj(q).unsqueeze(1)  # [N, 1, D]
        k = self.k_proj(exo_seq)  # [N, Ce, D]
        v = self.v_proj(exo_seq)  # [N, Ce, D]

        scale = self.attn_dim ** -0.5
        attn_logits = (q * k).sum(dim=-1) * scale  # [N, Ce]
        attn = torch.softmax(attn_logits, dim=-1)
        attn = self.dropout(attn)
        ctx = (attn.unsqueeze(-1) * v).sum(dim=1)  # [N, D]

        delta = self.out_proj(ctx).view(B, T, H, W, 1).permute(0, 1, 4, 2, 3).contiguous()
        ndvi_fused = ndvi + torch.sigmoid(self.gate) * delta

        x_out = x.clone()
        x_out[:, :, 0:1] = ndvi_fused
        return x_out


class BeyondHabLSTM_Model(nn.Module):
    r"""BeyondHabLSTM Model

    Implementation of the BeyondHabLSTM video prediction model.

    """

    def __init__(self, in_shape, hid_S=16, hid_T=256, N_S=4, N_T=4, model_type='gSTA',
                 mlp_ratio=8., drop=0.0, drop_path=0.0, spatio_kernel_enc=3,
                 spatio_kernel_dec=3, **kwargs):
        super(BeyondHabLSTM_Model, self).__init__()
        T, C, H, W = in_shape  # T is pre_seq_length
        H, W = int(H / 2**(N_S/2)), int(W / 2**(N_S/2))  # downsample 1 / 2**(N_S/2)

        self.use_exo_cross_attn = bool(kwargs.get('use_exo_cross_attn', False))
        self.exo_channels = int(kwargs.get('exo_channels', 3))
        if self.use_exo_cross_attn:
            self.exo_fuse = ExoCrossAttnFuse(
                exo_channels=self.exo_channels,
                attn_dim=int(kwargs.get('exo_attn_dim', 16)),
                dropout=float(kwargs.get('exo_attn_drop', 0.0)),
            )
        else:
            self.exo_fuse = None

        self.enc = Encoder(C, hid_S, N_S, spatio_kernel_enc)
        self.dec = Decoder(hid_S, C, N_S, spatio_kernel_dec)

        model_type = 'gsta' if model_type is None else model_type.lower()
        if model_type == 'pyraformer':
            self.hid = TemporalPyraformerMid(
                seq_len=T,
                d_model=hid_S,
                n_head=kwargs.get('pyra_n_head', 4),
                d_k=kwargs.get('pyra_d_k', None),
                d_v=kwargs.get('pyra_d_v', None),
                d_inner=kwargs.get('pyra_d_inner', None),
                dropout=kwargs.get('pyra_dropout', 0.1),
                window_size=kwargs.get('pyra_window', 4),
                stride=kwargs.get('pyra_stride', 2),
                n_layer=kwargs.get('pyra_layers', 2),
            )
        elif model_type == 'vmamba_pyra':
            self.hid = VMambaPlusPyraMid(
                seq_len=T,
                hid_S=hid_S,
                hid_T=hid_T,
                N_T=N_T,
                input_resolution=(H, W),
                mlp_ratio=mlp_ratio,
                drop=drop,
                drop_path=drop_path,
                pyra_n_head=kwargs.get('pyra_n_head', 4),
                pyra_d_k=kwargs.get('pyra_d_k', None),
                pyra_d_v=kwargs.get('pyra_d_v', None),
                pyra_d_inner=kwargs.get('pyra_d_inner', None),
                pyra_window=kwargs.get('pyra_window', 4),
                pyra_stride=kwargs.get('pyra_stride', 2),
                pyra_layers=kwargs.get('pyra_layers', 2),
            )
        elif model_type == 'vmamba_pyra_s':
            self.hid = VMambaPyraMid(
                seq_len=T,
                hid_S=hid_S,
                depth=kwargs.get('vmamba_s_depth', 2),
                drop=drop,
                drop_path=drop_path,
                pyra_n_head=kwargs.get('pyra_n_head', 4),
                pyra_d_k=kwargs.get('pyra_d_k', None),
                pyra_d_v=kwargs.get('pyra_d_v', None),
                pyra_d_inner=kwargs.get('pyra_d_inner', None),
                pyra_window=kwargs.get('pyra_window', 4),
                pyra_stride=kwargs.get('pyra_stride', 2),
                pyra_layers=kwargs.get('pyra_layers', 2),
            )
        elif model_type == 'incepu':
            self.hid = MidIncepNet(T*hid_S, hid_T, N_T)
        else:
            self.hid = MidMetaNet(T*hid_S, hid_T, N_T,
                input_resolution=(H, W), model_type=model_type,
                mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)

    def forward(self, x_raw):
        if self.exo_fuse is not None:
            x_raw = self.exo_fuse(x_raw)

        B, T, C, H, W = x_raw.shape
        x = x_raw.view(B*T, C, H, W)

        embed, skip = self.enc(x)
        _, C_, H_, W_ = embed.shape

        z = embed.view(B, T, C_, H_, W_)
        hid = self.hid(z)
        hid = hid.reshape(B*T, C_, H_, W_)

        Y = self.dec(hid, skip)
        Y = Y.reshape(B, T, C, H, W)

        return Y


def sampling_generator(N, reverse=False):
    samplings = [False, True] * (N // 2)
    if reverse: return list(reversed(samplings[:N]))
    else: return samplings[:N]


class Encoder(nn.Module):
    """3D Encoder for BeyondHabLSTM."""

    def __init__(self, C_in, C_hid, N_S, spatio_kernel):
        samplings = sampling_generator(N_S)
        super(Encoder, self).__init__()
        self.enc = nn.Sequential(
              ConvSC( C_in, C_hid, spatio_kernel, downsampling=samplings[0]),
            *[ConvSC(C_hid, C_hid, spatio_kernel, downsampling=s) for s in samplings[1:]]
        )

    def forward(self, x):  # B*4, 3, 128, 128
        enc1 = self.enc[0](x)
        latent = enc1
        for i in range(1, len(self.enc)):
            latent = self.enc[i](latent)
        return latent, enc1


class Decoder(nn.Module):
    """3D Decoder for BeyondHabLSTM."""

    def __init__(self, C_hid, C_out, N_S, spatio_kernel):
        samplings = sampling_generator(N_S, reverse=True)
        super(Decoder, self).__init__()
        self.dec = nn.Sequential(
            *[ConvSC(C_hid, C_hid, spatio_kernel, upsampling=s) for s in samplings[:-1]],
              ConvSC(C_hid, C_hid, spatio_kernel, upsampling=samplings[-1])
        )
        self.readout = nn.Conv2d(C_hid, C_out, 1)

    def forward(self, hid, enc1=None):
        for i in range(0, len(self.dec)-1):
            hid = self.dec[i](hid)
        Y = self.dec[-1](hid + enc1)
        Y = self.readout(Y)
        return Y


class MidIncepNet(nn.Module):
    """The hidden translator of IncepNet for BeyondHabLSTM."""

    def __init__(self, channel_in, channel_hid, N2, incep_ker=[3,5,7,11], groups=8, **kwargs):
        super(MidIncepNet, self).__init__()
        assert N2 >= 2 and len(incep_ker) > 1
        self.N2 = N2
        enc_layers = [gInception_ST(
            channel_in, channel_hid//2, channel_hid, incep_ker= incep_ker, groups=groups)]
        for i in range(1,N2-1):
            enc_layers.append(
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        enc_layers.append(
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        dec_layers = [
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups)]
        for i in range(1,N2-1):
            dec_layers.append(
                gInception_ST(2*channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        dec_layers.append(
                gInception_ST(2*channel_hid, channel_hid//2, channel_in,
                              incep_ker=incep_ker, groups=groups))

        self.enc = nn.Sequential(*enc_layers)
        self.dec = nn.Sequential(*dec_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T*C, H, W)

        # encoder
        skips = []
        z = x
        for i in range(self.N2):
            z = self.enc[i](z)
            if i < self.N2-1:
                skips.append(z)
        # decoder
        z = self.dec[0](z)
        for i in range(1,self.N2):
            z = self.dec[i](torch.cat([z, skips[-i]], dim=1) )

        y = z.reshape(B, T, C, H, W)
        return y


class MetaBlock(nn.Module):
    """The hidden translator of MetaFormer for BeyondHabLSTM."""

    def __init__(self, in_channels, out_channels, input_resolution=None, model_type=None,
                 mlp_ratio=8., drop=0.0, drop_path=0.0, layer_i=0):
        super(MetaBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        model_type = model_type.lower() if model_type is not None else 'gsta'

        if model_type == 'gsta':
            self.block = GASubBlock(
                in_channels, kernel_size=21, mlp_ratio=mlp_ratio,
                drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        elif model_type == 'vmamba':
            self.block = VMambaSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'convmixer':
            self.block = ConvMixerSubBlock(in_channels, kernel_size=11, activation=nn.GELU)
        elif model_type == 'convnext':
            self.block = ConvNeXtSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'hornet':
            self.block = HorNetSubBlock(in_channels, mlp_ratio=mlp_ratio, drop_path=drop_path)
        elif model_type == 'mlp':
            self.block = MLPMixerSubBlock(
                in_channels, input_resolution, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'moga':
            self.block = MogaSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop_rate=drop, drop_path_rate=drop_path)
        elif model_type == 'poolformer':
            self.block = PoolFormerSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'swin':
            self.block = SwinSubBlock(
                in_channels, input_resolution, layer_i=layer_i, mlp_ratio=mlp_ratio,
                drop=drop, drop_path=drop_path)
        elif model_type == 'uniformer':
            block_type = 'MHSA' if in_channels == out_channels and layer_i > 0 else 'Conv'
            self.block = UniformerSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop,
                drop_path=drop_path, block_type=block_type)
        elif model_type == 'van':
            self.block = VANSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        elif model_type == 'vit':
            self.block = ViTSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        else:
            assert False and "Invalid model_type in BeyondHabLSTM"

        if in_channels != out_channels:
            self.reduction = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        z = self.block(x)
        return z if self.in_channels == self.out_channels else self.reduction(z)


class VMambaPlusPyraMid(nn.Module):
    """Keep VMamba MidMetaNet and add explicit temporal Pyraformer."""

    def __init__(self, seq_len, hid_S, hid_T, N_T, input_resolution, mlp_ratio,
                 drop, drop_path, pyra_n_head, pyra_d_k, pyra_d_v, pyra_d_inner,
                 pyra_window, pyra_stride, pyra_layers):
        super().__init__()
        # Do spatial modeling per frame on C=hid_S (no T*C temporal mixing).
        self.spatial = SpatialVMambaStack(
            channels=hid_S,
            depth=N_T,
            drop=drop,
            drop_path=drop_path,
        )
        self.temporal = TemporalPyraformerMid(
            seq_len=seq_len,
            d_model=hid_S,
            n_head=pyra_n_head,
            d_k=pyra_d_k,
            d_v=pyra_d_v,
            d_inner=pyra_d_inner,
            dropout=drop,
            window_size=pyra_window,
            stride=pyra_stride,
            n_layer=pyra_layers,
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        z = x.reshape(B * T, C, H, W)
        z = self.spatial(z)
        x = z.reshape(B, T, C, H, W)
        x = self.temporal(x)
        return x


class SpatialVMambaStack(nn.Module):
    """Lightweight spatial VMamba stack used by vmamba_pyra_s."""

    def __init__(self, channels, depth=2, drop=0.0, drop_path=0.1):
        super().__init__()
        depth = max(1, int(depth))
        dpr = [x.item() for x in torch.linspace(1e-2, drop_path, depth)]
        self.blocks = nn.ModuleList([
            VMambaSubBlock(channels, drop=drop, drop_path=dpr[i])
            for i in range(depth)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class VMambaPyraMid(nn.Module):
    """Lightweight VMamba + temporal Pyraformer branch (historical small model)."""

    def __init__(self, seq_len, hid_S, depth, drop, drop_path, pyra_n_head, pyra_d_k, pyra_d_v,
                 pyra_d_inner, pyra_window, pyra_stride, pyra_layers):
        super().__init__()
        # Keep spatial VMamba lightweight: process each frame independently on C=hid_S.
        channels = hid_S
        self.spatial = SpatialVMambaStack(
            channels=channels,
            depth=depth,
            drop=drop,
            drop_path=drop_path,
        )
        self.temporal = TemporalPyraformerMid(
            seq_len=seq_len,
            d_model=hid_S,
            n_head=pyra_n_head,
            d_k=pyra_d_k,
            d_v=pyra_d_v,
            d_inner=pyra_d_inner,
            dropout=drop,
            window_size=pyra_window,
            stride=pyra_stride,
            n_layer=pyra_layers,
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        # Apply spatial stack per frame (BT, C, H, W) to avoid T*C channel expansion.
        z = x.reshape(B * T, C, H, W)
        z = self.spatial(z)
        z = z.reshape(B, T, C, H, W)
        z = self.temporal(z)
        return z


class MidMetaNet(nn.Module):
    """The hidden translator of MetaFormer for BeyondHabLSTM."""

    def __init__(self, channel_in, channel_hid, N2,
                 input_resolution=None, model_type=None,
                 mlp_ratio=4., drop=0.0, drop_path=0.1):
        super(MidMetaNet, self).__init__()
        assert N2 >= 2 and mlp_ratio > 1
        self.N2 = N2
        dpr = [  # stochastic depth decay rule
            x.item() for x in torch.linspace(1e-2, drop_path, self.N2)]

        # downsample
        enc_layers = [MetaBlock(
            channel_in, channel_hid, input_resolution, model_type,
            mlp_ratio, drop, drop_path=dpr[0], layer_i=0)]
        # middle layers
        for i in range(1, N2-1):
            enc_layers.append(MetaBlock(
                channel_hid, channel_hid, input_resolution, model_type,
                mlp_ratio, drop, drop_path=dpr[i], layer_i=i))
        # upsample
        enc_layers.append(MetaBlock(
            channel_hid, channel_in, input_resolution, model_type,
            mlp_ratio, drop, drop_path=drop_path, layer_i=N2-1))
        self.enc = nn.Sequential(*enc_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T*C, H, W)

        z = x
        for i in range(self.N2):
            z = self.enc[i](z)
        y = z.reshape(B, T, C, H, W)
        return y
