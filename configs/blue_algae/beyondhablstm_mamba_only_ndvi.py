method = 'BeyondHabLSTM'

# model
spatio_kernel_enc = 3
spatio_kernel_dec = 3
model_type = 'vmamba_pyra'
hid_S = 64
hid_T = 512
N_T = 8
N_S = 4

# training
lr = 1e-3
batch_size = 16
drop_path = 0
sched = 'onecycle'

# NDVI-only ablation: input and target both use the NDVI channel.
input_ndvi_only = True
predict_ndvi_only = True
use_exo_cross_attn = False

exo_channels = 3
exo_attn_dim = 16
exo_attn_drop = 0.0
