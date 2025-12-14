"""
LSTM Training Wrapper with Metrics Recording
Records training time, memory usage, and loss curves for all LSTM models.

Usage in Colab (from project root):
    import sys
    sys.path.insert(0, 'lstm')
    from train_and_record import train_and_record_lstm
    results = train_and_record_lstm('tiny')
"""

import time
import torch
import subprocess
import re
import json
import os

def train_and_record_lstm(model_name):
    """
    Train an LSTM model and record all metrics.
    
    Args:
        model_name: 'tiny', 'small', 'medium', 'large', or 'xl'
    
    Returns:
        Dictionary with all training metrics
    """
    
    print("="*80)
    print(f"TRAINING LSTM {model_name.upper()}")
    print("="*80)

    # Config path (relative to lstm/ folder)
    config_path = f'lstm/config/train_lstm_{model_name}.py'
    
    # Clear GPU memory
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Setup logging directory
    log_dir = '/content/drive/MyDrive/music_scaling_project/training_logs_lstm'
    os.makedirs(log_dir, exist_ok=True)
    log_path = f'{log_dir}/{model_name}_full_log.txt'

    print(f"\nStarting training...")
    print(f"Log file: {log_path}\n")

    start_time = time.time()

    # Training command (run from lstm/ folder)
    cmd = ['python', 'lstm/train_lstm.py', config_path]

    peak_memory_gb = 0.0

    # Run training with output capture
    with open(log_path, 'w') as log_file:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )

        # GPU memory monitoring thread
        import threading
        import time as time_module

        def monitor_gpu():
            nonlocal peak_memory_gb
            while process.poll() is None:
                try:
                    result = subprocess.run(
                        ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                        capture_output=True,
                        text=True
                    )
                    if result.returncode == 0:
                        memory_mb = float(result.stdout.strip())
                        memory_gb = memory_mb / 1024
                        peak_memory_gb = max(peak_memory_gb, memory_gb)
                except:
                    pass
                time_module.sleep(2)

        monitor_thread = threading.Thread(target=monitor_gpu, daemon=True)
        monitor_thread.start()

        # Stream output
        for line in process.stdout:
            print(line, end='')
            log_file.write(line)

        process.wait()
        monitor_thread.join(timeout=1)

    end_time = time.time()
    wall_clock_seconds = end_time - start_time
    wall_clock_minutes = wall_clock_seconds / 60

    print(f"\n{'='*80}")
    print(f"LSTM {model_name.upper()} TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Wall-clock time: {wall_clock_minutes:.2f} minutes ({wall_clock_seconds:.1f} seconds)")
    print(f"Peak GPU memory: {peak_memory_gb:.2f} GB")

    # Parse training log
    print(f"\nParsing training log...")

    with open(log_path, 'r') as f:
        log_text = f.read()

    # Extract number of parameters
    param_match = re.search(r'number of parameters: ([\d.]+)M', log_text)
    if param_match:
        num_parameters = float(param_match.group(1)) * 1e6
    else:
        num_parameters = None

    # Extract loss curves
    eval_pattern = r'step (\d+): train loss ([\d.]+), val loss ([\d.]+)'
    iterations = []
    train_losses = []
    val_losses = []

    for match in re.finditer(eval_pattern, log_text):
        iterations.append(int(match.group(1)))
        train_losses.append(float(match.group(2)))
        val_losses.append(float(match.group(3)))

    # Extract final loss
    final_pattern = r'FINAL: train loss ([\d.]+), val loss ([\d.]+)'
    final_match = re.search(final_pattern, log_text)

    if final_match:
        final_train_loss = float(final_match.group(1))
        final_val_loss = float(final_match.group(2))
    elif train_losses:
        final_train_loss = train_losses[-1]
        final_val_loss = val_losses[-1]
    else:
        final_train_loss = None
        final_val_loss = None

    print(f"Loss evaluation points: {len(iterations)}")
    print(f"Parameters: {num_parameters/1e6:.2f}M" if num_parameters else "⚠️ Parameters not found")
    print(f"Final val loss: {final_val_loss:.4f}" if final_val_loss else "⚠️ Final loss not found")

    # Compile results
    results = {
        'model_name': model_name,
        'architecture': 'LSTM',
        'num_parameters': num_parameters,
        'wall_clock_time_seconds': wall_clock_seconds,
        'wall_clock_time_minutes': wall_clock_minutes,
        'peak_memory_gb': peak_memory_gb,
        'final_train_loss': final_train_loss,
        'final_val_loss': final_val_loss,
        'loss_curves': {
            'iterations': iterations,
            'train_losses': train_losses,
            'val_losses': val_losses,
        }
    }

    # Save metrics
    json_path = f'{log_dir}/{model_name}_metrics.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Metrics saved to: {json_path}\n")

    return results
