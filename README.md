# Music Scaling Project

This repository contains the code for the **Music Scaling Project**, which studies
scaling laws for symbolic-music modeling using both Transformer and LSTM language models.
The implementation is based on nanoGPT-style decoder-only transformers and a
parameter-matched LSTM family.

The code is designed to run primarily on **Google Colab**, but can also run locally with modifications using a GPU.

## Repository Structure

```
├── nanoGPT/                    # Implementation for Transformer
├── LSTM/                       # Implementation for Transformer
│
├── generated_samples/          # Generated music (text + MIDI)
├── evaluation_results/         # Metrics and plots from evaluation
│
├── music_data_prep.ipynb       # Main preprocessing pipeline
├── trans_model_design.ipynb    # Transformer design and training script
├── lstm_model_design.ipynb     # LSTM design and training script 
├── generate_samples.ipynb      # Sample generation
├── evaluation_complete.ipynb   # Full evaluation and scaling plots
│
├── requirements.txt
└── README.md
```
After running the project you will get:
```
├── midi_files/                 # Raw MIDI input files
├── text_files/                 # Converted text (MIDI → custom text format)
├── text_files_canonical/       # Normalized canonical text (chords decomposed, durations quantized)
├── text_files_tokenized/       # Tokenized dataset (.bin + .meta)
├── data_splits/                # Final train/val/test splits
├── training_logs/              # Transformer logs
├── checkpoints/                # Checkpoints for Transformer
└── training_logs_lstm/         # LSTM logs
```

## Running the Project
To reproduce all results—from preprocessing to model training, evaluation, and sample generation, simply follow the steps below.

### 1. Mount the Repository in Google Colab
#### Upload to Google Colab and run:
```bash
from google.colab import drive

drive.mount('/content/drive')

%cd /content/drive/MyDrive/music_scaling_project
```
#### Install dependencies:
```bash
!pip install -r requirements.txt
```
### 2. Data Preprocessing
#### Run the preprocessing notebook:
```
music_data_prep.ipynb
```
#### This notebook performs all dataset preparation steps:
```
MIDI → custom text conversion

Chord decomposition

Duration quantization

Vocabulary extraction

Tokenization

Train/Val/Test split
```

#### Outputs will be saved into:
```
text_files/

text_files_canonical/

text_files_tokenized/

data_splits/
```
### 3. Train Transformer Models
#### Run:
```
trans_model_design.ipynb
```
#### This notebook:
```
Defines Tiny → XL Transformer sizes

Trains each model for exactly one epoch (≈103M tokens)

Computes training/validation loss & perplexity

Fits transformer scaling laws
```
#### Outputs:
```
Logs training curves to training_logs/

Saves model checkpoints to checkpoints/

All hyperparameters are preconfigured.
```
### 4. Train LSTM Models
#### Run:
```
lstm_model_design.ipynb
```
#### This notebook:
```
Defines parameter-matched LSTM architectures

Ensures equal tokens-per-iteration with the Transformer setup

Computes training/validation loss & perplexity

Fits LSTM scaling laws
```
#### Logs stored to training_logs_lstm/

### 5. Generate Music Samples
#### Run:
```
generate_samples.ipynb
```
#### This notebook generates:
```
Unconditional samples (512 tokens)

Conditional samples using a 128-token prefix

Both text and MIDI outputs
```
#### Results will be saved to:
```
generated_samples/
```
### 6. Evaluation and Sample Analysis
#### Run:
```
evaluation_complete.ipynb
```
#### This notebook:
```
Load and evaluate generated samples
```

#### Saves outputs to:
```
evaluation_results/

results.json
```