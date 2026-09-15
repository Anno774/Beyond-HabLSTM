import torch
import torch.nn as nn


class BasicConv(nn.Module):

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, relu=True, bn=True, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(
            in_planes, out_planes, kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation, groups=groups, bias=bias
        )
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class ZPool(nn.Module):

    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)


class AttentionGate(nn.Module):

    def __init__(self):
        super().__init__()
        kernel_size = 7
        self.compress = ZPool()
        self.conv = BasicConv(
            2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2,
            relu=False, bn=False
        )

    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.conv(x_compress)
        scale = torch.sigmoid_(x_out)
        return x * scale


class TripletAttention(nn.Module):

    def __init__(self, no_spatial=False):
        super().__init__()
        self.cw = AttentionGate()
        self.hc = AttentionGate()
        self.no_spatial = no_spatial
        if not no_spatial:
            self.hw = AttentionGate()

    def forward(self, x):
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.cw(x_perm1)
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.hc(x_perm2)
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()
        if not self.no_spatial:
            x_out = self.hw(x)
            x_out = (x_out + x_out11 + x_out21) / 3
        else:
            x_out = (x_out11 + x_out21) / 2
        return x_out


class SpatiotemporalLSTM(nn.Module):

    def __init__(self, in_channels, hidden_channels, kernel_size, forget_bias=0.01):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.forget_bias = forget_bias
        padding = (kernel_size // 2, kernel_size // 2)
        kernel_size = (kernel_size, kernel_size)

        self.conv_x = nn.Conv2d(in_channels, hidden_channels * 7, kernel_size, padding=padding, stride=1)
        self.conv_h = nn.Conv2d(hidden_channels, hidden_channels * 4, kernel_size, padding=padding, stride=1)
        self.conv_m = nn.Conv2d(hidden_channels, hidden_channels * 3, kernel_size, padding=padding, stride=1)
        self.conv_o = nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size, padding=padding, stride=1)
        self.conv1x1 = nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x, h, c, m):
        x_conv = self.conv_x(x)
        h_conv = self.conv_h(h)
        m_conv = self.conv_m(m)
        x_concat = torch.layer_norm(x_conv, x_conv.shape[1:])
        h_concat = torch.layer_norm(h_conv, h_conv.shape[1:])
        m_concat = torch.layer_norm(m_conv, m_conv.shape[1:])

        g_x, i_x, f_x, gg_x, ii_x, ff_x, o_x = torch.split(x_concat, self.hidden_channels, dim=1)
        g_h, i_h, f_h, o_h = torch.split(h_concat, self.hidden_channels, dim=1)
        gg_m, ii_m, ff_m = torch.split(m_concat, self.hidden_channels, dim=1)

        g = torch.tanh(g_x + g_h)
        i = torch.sigmoid(i_x + i_h)
        f = torch.sigmoid(f_x + f_h + self.forget_bias)
        c = f * c + i * g

        gg = torch.tanh(gg_x + gg_m)
        ii = torch.sigmoid(ii_x + ii_m)
        ff = torch.sigmoid(ff_x + ff_m)
        m = ff * m + ii * gg

        states = torch.cat([c, m], dim=1)
        o = torch.sigmoid(o_x + o_h + self.conv_o(states))
        h = o * torch.tanh(self.conv1x1(states))
        return h, c, m


class CxDiffMem(nn.Module):

    def __init__(self, in_channels, hidden_channels, kernel_size, forget_bias=0.01):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.forget_bias = forget_bias
        padding = (kernel_size // 2, kernel_size // 2)
        kernel_size = (kernel_size, kernel_size)
        self.conv_h_diff = nn.Conv2d(2 * in_channels, hidden_channels * 4, kernel_size, padding=padding, stride=1)
        self.conv_n = nn.Conv2d(hidden_channels, hidden_channels * 3, kernel_size, padding=padding, stride=1)
        self.conv_w_no = nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=padding, stride=1)

    def forward(self, h_diff, n):
        h_diff_conv = self.conv_h_diff(h_diff)
        n_conv = self.conv_n(n)
        h_diff_concat = torch.layer_norm(h_diff_conv, h_diff_conv.shape[1:])
        n_concat = torch.layer_norm(n_conv, n_conv.shape[1:])
        g_h, i_h, f_h, o_h = torch.split(h_diff_concat, self.hidden_channels, dim=1)
        g_n, i_n, f_n = torch.split(n_concat, self.hidden_channels, dim=1)

        g = torch.tanh(g_h + g_n)
        i = torch.sigmoid(i_h + i_n)
        f = torch.sigmoid(f_h + f_n + self.forget_bias)
        n = f * n + i * g

        o_n_conv = self.conv_w_no(n)
        o_n = torch.layer_norm(o_n_conv, o_n_conv.shape[1:])
        o = torch.sigmoid(o_h + o_n)
        d = o * torch.tanh(n)
        return n, d


class HDiffMem(nn.Module):

    def __init__(self, in_channels, hidden_channels, kernel_size, forget_bias=0.01):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.forget_bias = forget_bias
        padding = (kernel_size // 2, kernel_size // 2)
        kernel_size = (kernel_size, kernel_size)
        self.conv_h_diff = nn.Conv2d(in_channels, hidden_channels * 4, kernel_size, padding=padding, stride=1)
        self.conv_n = nn.Conv2d(hidden_channels, hidden_channels * 3, kernel_size, padding=padding, stride=1)
        self.conv_w_no = nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=padding, stride=1)

    def forward(self, h_diff, n):
        h_diff_conv = self.conv_h_diff(h_diff)
        n_conv = self.conv_n(n)
        h_diff_concat = torch.layer_norm(h_diff_conv, h_diff_conv.shape[1:])
        n_concat = torch.layer_norm(n_conv, n_conv.shape[1:])
        g_h, i_h, f_h, o_h = torch.split(h_diff_concat, self.hidden_channels, dim=1)
        g_n, i_n, f_n = torch.split(n_concat, self.hidden_channels, dim=1)

        g = torch.tanh(g_h + g_n)
        i = torch.sigmoid(i_h + i_n)
        f = torch.sigmoid(f_h + f_n + self.forget_bias)
        n = f * n + i * g

        o_n_conv = self.conv_w_no(n)
        o_n = torch.layer_norm(o_n_conv, o_n_conv.shape[1:])
        o = torch.sigmoid(o_h + o_n)
        d = o * torch.tanh(n)
        return n, d


class MyLSTMCell(nn.Module):

    def __init__(self, in_channels, hidden_channels, kernel_size, forget_bias=0.01):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.forget_bias = forget_bias
        padding = (kernel_size // 2, kernel_size // 2)
        kernel_size_2d = (kernel_size, kernel_size)

        self.conv_x = nn.Conv2d(in_channels, hidden_channels * 7, kernel_size_2d, padding=padding, stride=1)
        self.conv_h = nn.Conv2d(hidden_channels, hidden_channels * 4, kernel_size_2d, padding=padding, stride=1)
        self.conv_m = nn.Conv2d(hidden_channels, hidden_channels * 3, kernel_size_2d, padding=padding, stride=1)

        self.conv_i_c = nn.Conv2d(hidden_channels, hidden_channels, kernel_size_2d, padding=padding, stride=1)
        self.conv_f_c = nn.Conv2d(hidden_channels, hidden_channels, kernel_size_2d, padding=padding, stride=1)
        self.conv_o_c = nn.Conv2d(hidden_channels, hidden_channels, kernel_size_2d, padding=padding, stride=1)
        self.conv_o_m = nn.Conv2d(hidden_channels, hidden_channels, kernel_size_2d, padding=padding, stride=1)
        self.conv1x1 = nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=1, padding=0, stride=1)

        self.cx_diff_mem = CxDiffMem(hidden_channels, hidden_channels, kernel_size)
        self.h_diff_mem = HDiffMem(hidden_channels, hidden_channels, kernel_size)
        self.conv_dt = nn.Conv2d(hidden_channels, hidden_channels, kernel_size_2d, padding=padding, stride=1)
        self.conv_dl = nn.Conv2d(hidden_channels, hidden_channels, kernel_size_2d, padding=padding, stride=1)

    def forward(self, t_diff, l_diff, x, c, h, m, dt, dl):
        x_conv = self.conv_x(x)
        h_conv = self.conv_h(h)
        m_conv = self.conv_m(m)
        x_concat = torch.layer_norm(x_conv, x_conv.shape[1:])
        h_concat = torch.layer_norm(h_conv, h_conv.shape[1:])
        m_concat = torch.layer_norm(m_conv, m_conv.shape[1:])

        g_x, i_x, f_x, gg_x, ii_x, ff_x, o_x = torch.split(x_concat, self.hidden_channels, dim=1)
        g_h, i_h, o_h, f_h = torch.split(h_concat, self.hidden_channels, dim=1)
        gg_m, ii_m, ff_m = torch.split(m_concat, self.hidden_channels, dim=1)

        g = torch.tanh(g_x + g_h)
        i = torch.sigmoid(i_x + i_h + torch.tanh(self.conv_i_c(c)))

        dt, ft = self.cx_diff_mem(t_diff, dt)
        dl, fl = self.h_diff_mem(l_diff, dl)

        f = torch.sigmoid(
            f_x + f_h + torch.tanh(self.conv_f_c(c)) + torch.tanh(self.conv_dt(ft)) + self.forget_bias
        )
        c = f * c + i * g

        gg = torch.tanh(gg_x + gg_m)
        ii = torch.sigmoid(ii_x + ii_m)
        ff = torch.sigmoid(ff_x + ff_m + self.forget_bias)
        m = ff * m + ii * gg

        o = torch.sigmoid(
            o_x + o_h + torch.tanh(self.conv_o_c(c)) + torch.tanh(self.conv_o_m(m)) + torch.tanh(self.conv_dl(fl))
        )
        states = torch.cat([c, m], dim=1)
        h = o * torch.tanh(self.conv1x1(states))
        return c, h, m, dt, dl


class HabLSTM(nn.Module):

    def __init__(self, input_size, output_chans, hidden_size=64, filter_size=3, num_layers=4):
        super().__init__()
        self.n_layers = num_layers
        self.hidden_size = hidden_size
        self.embed = nn.Conv2d(input_size, hidden_size, kernel_size=1, stride=1, padding=0)

        lstm = [SpatiotemporalLSTM(hidden_size, hidden_size, filter_size)]
        for _ in range(1, num_layers):
            lstm.append(MyLSTMCell(hidden_size, hidden_size, filter_size))
        self.lstm = nn.ModuleList(lstm)

        self.output = nn.Conv2d(hidden_size, output_chans, kernel_size=1, stride=1, padding=0)
        self.ta = TripletAttention()

    def forward(self, frames, in_len, out_len):
        device = frames[0].device
        batch, _, height, width = frames[0].shape

        h, glob_prev, glob_cur, c = [], [], [], []
        dt = torch.zeros(batch, self.hidden_size, height, width, device=device)
        dl = torch.zeros(batch, self.hidden_size, height, width, device=device)
        m = torch.zeros(batch, self.hidden_size, height, width, device=device)

        for _ in range(self.n_layers):
            zero_h = torch.zeros(batch, self.hidden_size, height, width, device=device)
            zero_glob = torch.zeros(batch, 2 * self.hidden_size, height, width, device=device)
            c.append(zero_h)
            h.append(zero_h)
            glob_prev.append(zero_glob)
            glob_cur.append(zero_glob)

        outputs = []
        x_gen = None
        for t in range(in_len + out_len):
            inputs = frames[t] if t < in_len else x_gen
            inputs = self.embed(inputs)

            concat_cx = torch.cat([c[0], inputs], dim=1)
            glob_cur[0] = concat_cx + self.ta(concat_cx)
            h[0], c[0], m = self.lstm[0](inputs, h[0], c[0], m)
            diff_l = h[0] - h[0]

            for i in range(1, self.n_layers):
                diff_t = glob_prev[i - 1] - glob_prev[i - 1] if t == 0 else glob_cur[i - 1] - glob_prev[i - 1]
                concat_cx = torch.cat([c[i], h[i - 1]], dim=1)
                glob_cur[i] = concat_cx + self.ta(concat_cx)
                c[i], h[i], m, dt, dl = self.lstm[i](diff_t, diff_l, h[i - 1], c[i], h[i], m, dt, dl)
                diff_l = h[i] - h[i - 1]

            glob_prev = [g.clone() for g in glob_cur]
            x_gen = self.output(h[-1])
            outputs.append(x_gen)

        return outputs


class HabLSTM_Model(nn.Module):
    """Wrapper that adapts HabLSTM to the repository's [B, T, C, H, W] training flow."""

    def __init__(self, in_shape, pre_seq_length, aft_seq_length, hidden_size=64,
                 filter_size=3, num_layers=4, **kwargs):
        super().__init__()
        _, channels, _, _ = in_shape
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.model = HabLSTM(
            input_size=channels,
            output_chans=channels,
            hidden_size=hidden_size,
            filter_size=filter_size,
            num_layers=num_layers,
        )

    def forward(self, batch_x):
        frames = [batch_x[:, t] for t in range(batch_x.shape[1])]
        outputs = self.model(frames, in_len=self.pre_seq_length, out_len=self.aft_seq_length)
        pred = torch.stack(outputs[self.pre_seq_length:], dim=1)
        return pred
