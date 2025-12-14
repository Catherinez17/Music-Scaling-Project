# Music Scaling Law - Large Model Configuration
# Re-training with full metrics tracking

# Model architecture
n_layer = 10
n_head = 10
n_embd = 600
vocab_size = 521
block_size = 256
dropout = 0.1
bias = True

# Data
dataset = 'music'
data_dir = '/content/drive/MyDrive/music_scaling_project/data_splits'
out_dir = '/content/drive/MyDrive/music_scaling_project/checkpoints_new/large'

# Training
batch_size = 32
gradient_accumulation_steps = 8
max_iters = 1575  # Exactly 1 epoch
learning_rate = 3e-4
warmup_iters = 100
lr_decay_iters = 1575
min_lr = 3e-5

# Evaluation
eval_interval = 500
eval_iters = 200
log_interval = 10

# System
device = 'cuda'
dtype = 'bfloat16'
compile = True

# Checkpointing
wandb_log = False
always_save_checkpoint = True
