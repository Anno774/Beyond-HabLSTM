method = 'MAD'

# KBS-MAD core
scaling_coeff = 0.1

# training
lr = 1e-4
batch_size = 8
val_batch_size = 8
sched = 'onecycle'

# keep x/y channels consistent for recurrent-style predictors in this benchmark setup
predict_ndvi_only = True
