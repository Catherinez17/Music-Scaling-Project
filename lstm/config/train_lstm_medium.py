# Music Scaling Law - LSTM Medium Model Configuration

# Model architecture
n_layer = 3
n_embd = 1008
hidden_size = 1008
vocab_size = 521
block_size = 128
dropout = 0.1
bias = True

# Data
dataset = 'music'
data_dir = '/content/drive/MyDrive/music_scaling_project/data_splits'
out_dir = '/content/drive/MyDrive/music_scaling_project/training_logs_lstm/medium'

# Training
batch_size = 64
gradient_accumulation_steps = 8
max_iters = 1575
learning_rate = 3e-4
warmup_iters = 100
lr_decay_iters = 1575
min_lr = 3e-5
eval_interval = 500
eval_iters = 200
log_interval = 10

# System
device = 'cuda'
dtype = 'bfloat16'
compile = True

# Logging
wandb_log = False
always_save_checkpoint = True
