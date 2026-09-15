method = 'HABLSTM'
data_root = './data/blue_algae'

# model
hidden_size = 64
filter_size = 3
num_layers = 4

# training
lr = 1e-3
batch_size = 16
val_batch_size = 4
sched = 'onecycle'

loss_l1_weight = 0.0
loss_l2_weight = 1.0

predict_ndvi_only = True
