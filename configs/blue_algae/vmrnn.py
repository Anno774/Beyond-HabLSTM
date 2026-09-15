method = 'VMRNN'
vmrnn_variant = 'D'

# optimizer / training
lr = 1e-3
batch_size = 16
val_batch_size = 8
sched = 'onecycle'

# VMRNN core args
depths_downsample = [2, 2]
depths_upsample = [2, 2]
num_heads = [4, 8]
patch_size = 4
embed_dim = 64
depth = 4
d_state = 16
mlp_ratio = 4.0
drop = 0.0
drop_path = 0.0
window_size = 8

# for baseline compatibility first
predict_ndvi_only = False
