"""
LSTM Training Script for Music Scaling Law Project

Adapted from nanoGPT training script for LSTM models.
This script can run on a single GPU.
"""

import os
import sys
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

# Add parent directory to path to import model_lstm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_lstm import LSTMConfig, LSTMLanguageModel

# -----------------------------------------------------------------------------
# Default config values
# I/O
out_dir = 'out-lstm'
eval_interval = 500
log_interval = 10
eval_iters = 200
eval_only = False
always_save_checkpoint = True
init_from = 'scratch'  # 'scratch' or 'resume'

# wandb logging
wandb_log = False
wandb_project = 'music-lstm'
wandb_run_name = 'lstm-run'

# data
dataset = 'music'
data_dir = '/content/drive/MyDrive/music_scaling_project/data_splits'
gradient_accumulation_steps = 8
batch_size = 32
block_size = 128  # LSTM uses shorter sequences

# model - will be overridden by config file
n_layer = 2
n_embd = 192
hidden_size = 192
vocab_size = 521
dropout = 0.1
bias = True

# adamw optimizer
learning_rate = 3e-4
max_iters = 1575
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# learning rate decay settings
decay_lr = True
warmup_iters = 100
lr_decay_iters = 1575
min_lr = 3e-5

# DDP settings
backend = 'nccl'

# system
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = True

# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
# Load config file if provided
if len(sys.argv) > 1:
    config_file = sys.argv[1]
    print(f"Loading config from {config_file}")
    with open(config_file, 'r') as f:
        exec(f.read())
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

# Various inits, derived attributes, I/O setup
ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1

tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
if master_process:
    print(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# Data loader
def get_batch(split):
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# Init iteration counters
iter_num = 0
best_val_loss = 1e9

# Attempt to derive vocab_size from dataset
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    if master_process:
        print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# Model init
model_args = dict(n_layer=n_layer, n_embd=n_embd, hidden_size=hidden_size, 
                  block_size=block_size, bias=bias, vocab_size=None, dropout=dropout)

if init_from == 'scratch':
    if master_process:
        print("Initializing a new LSTM model from scratch")
    if meta_vocab_size is None:
        print("defaulting to vocab_size of 521")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 521
    lstm_config = LSTMConfig(**model_args)
    model = LSTMLanguageModel(lstm_config)
elif init_from == 'resume':
    if master_process:
        print(f"Resuming training from {out_dir}")
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    for k in ['n_layer', 'n_embd', 'hidden_size', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    lstm_config = LSTMConfig(**model_args)
    model = LSTMLanguageModel(lstm_config)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']

# Crop block size if needed
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size

model.to(device)

# Count and log parameters
n_params = model.get_num_params()
if master_process:
    print(f"number of parameters: {n_params/1e6:.2f}M")

# Initialize GradScaler
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# Optimizer
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None

# Compile the model
if compile:
    if master_process:
        print("compiling the model... (takes a ~minute)")
    model = torch.compile(model)

# Wrap model in DDP container
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# Loss estimation function
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# Learning rate decay scheduler
def get_lr(it):
    # Linear warmup
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # Return min learning rate after decay period
    if it > lr_decay_iters:
        return min_lr
    # Cosine decay
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

# Logging
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# Training loop
X, Y = get_batch('train')
t0 = time.time()
local_iter_num = 0
raw_model = model.module if ddp else model

if master_process:
    print("\nStarting training loop...")
    print(f"Max iterations: {max_iters}")
    print(f"Eval interval: {eval_interval}")
    print(f"Log interval: {log_interval}")
    print()

while True:
    # Set learning rate
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # Evaluate and save checkpoint
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
            })
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                if master_process:
                    print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    
    if iter_num == 0 and eval_only:
        break

    # Forward backward update
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps
        X, Y = get_batch('train')
        scaler.scale(loss).backward()
    
    # Clip gradients
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    
    # Optimizer step
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    # Timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        lossf = loss.item() * gradient_accumulation_steps
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms")
    
    iter_num += 1
    local_iter_num += 1

    # Termination
    if iter_num > max_iters:
        break

# Final evaluation
if master_process:
    print("\nTraining complete! Running final evaluation...")
    final_losses = estimate_loss()
    final_train = float(final_losses['train'])
    final_val = float(final_losses['val'])
    print(f"FINAL: train loss {final_train:.4f}, val loss {final_val:.4f}")
    
    # Save final metrics
    try:
        import json
        metrics_path = os.path.join(out_dir, "metrics.jsonl")
        record = dict(
            iter_num=int(iter_num),
            model_args=model_args,
            n_params=int(n_params),
            final_train_loss=final_train,
            final_val_loss=final_val,
            max_iters=int(max_iters),
            tokens_per_iter=int(tokens_per_iter),
        )
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if master_process:
            print(f"Metrics saved to {metrics_path}")
    except Exception as e:
        print(f"Warning: failed to write metrics.jsonl: {e}")

if ddp:
    destroy_process_group()

if master_process:
    print("\nDone! ✓")
