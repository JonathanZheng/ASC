# Acoustic Scene Classification (DCASE 2024 Task 1)

**Data-Efficient Low-Complexity Acoustic Scene Classification**

Project implementing a lightweight student-teacher knowledge distillation framework for classifying urban acoustic scenes under strict resource constraints.

---

## 🎯 Project Overview

**Task**: Classify 5 urban acoustic scenes from 1-second audio clips
- **Classes**: `airport`, `metro_station`, `park`, `shopping_mall`, `street_traffic`
- **Devices**: 9 recording devices (3 real: A/B/C, 6 simulated: S1-S6)
- **Dataset**: TAU Urban Acoustic Scenes 2022 Mobile (Zenodo record 6337421)

**Constraints**:
- ✅ **Model size**: ≤ 128 KB (INT8 quantized)
- ✅ **Compute**: ≤ 30 million MACs
- ✅ **Data efficiency**: Low-resource splits (5%, 10%, 25% of training data)

---

## 🏗️ Project Structure

```
asc/
├── configs/
│   └── default.yaml              # All hyperparameters (single source of truth)
│
├── data/                         # Dataset (extract manually)
│   ├── airport/audio/
│   ├── metro_station/audio/
│   ├── park/audio/
│   ├── shopping_mall/audio/
│   ├── street_traffic/audio/
│   ├── splits/                   # Train/test/sub-split CSVs
│   └── teacher_logits.pt         # Pre-generated PaSST soft labels
│
├── experiments/                  # Training outputs (auto-created)
│   ├── baseline_150ep/           # Example: baseline run
│   │   ├── best.pt               # Best checkpoint (by validation macro accuracy)
│   │   ├── last.pt               # Final epoch checkpoint
│   │   ├── epoch_*.pt            # Periodic checkpoints
│   │   └── tb/                   # TensorBoard logs
│   └── kd_run/                   # Example: knowledge distillation run
│
├── scripts/
│   ├── extract_dataset.sh        # Extract 5 target classes from downloaded zips
│   ├── generate_splits.py        # Generate stratified train/test/sub-split CSVs
│   └── generate_teacher_logits.py # PaSST inference → soft labels for KD
│
├── src/
│   ├── data/
│   │   ├── dataset.py            # DCASE24Dataset (PyTorch Dataset)
│   │   └── transforms.py         # MelSpectrogram, SpecAugment, Mixup, etc.
│   ├── models/
│   │   ├── blocks.py             # InvertedResidualSS, SqueezeExcite
│   │   ├── sscp_mobile.py        # SSCP-Mobile architecture
│   │   └── teacher.py            # PaSST wrapper, fine-tuning, logit generation
│   ├── training/
│   │   ├── trainer.py            # Training loop (handles KD + augmentations)
│   │   ├── losses.py             # KDLoss, MixupKDLoss
│   │   ├── scheduler.py          # Cosine annealing with linear warmup
│   │   └── metrics.py            # Macro accuracy, per-class, per-device
│   ├── compression/
│   │   ├── pruning.py            # Global magnitude pruning
│   │   ├── quantization.py       # PTQ to INT8, optional QAT
│   │   └── size_check.py         # verify_constraints() — size + MACs checker
│   └── utils/
│       ├── config.py             # YAML config loader with dot-access
│       ├── device.py             # Auto-detect MPS/CUDA/CPU
│       └── checkpoint.py         # Save/load model checkpoints
│
├── notebooks/                    # Exploration and analysis notebooks
│
├── train.py                      # Main training entry point
├── evaluate.py                   # Evaluate checkpoint on test set
└── README.md                     # This file
```

---

## 🧠 Architecture: SSCP-Mobile

**Spatially Separable Convolution with Channel Projection**

A lightweight CNN architecture designed for efficient acoustic scene classification under strict resource constraints.

### Key Innovations

1. **Depthwise Factorization**: 3×3 convolutions factorized into 3×1 (time) + 1×3 (frequency)
2. **Inverted Residual Blocks**: MobileNetV2-style blocks with expansion → depthwise → projection
3. **Squeeze-and-Excite**: Channel attention (reduction=4) for better feature recalibration
4. **Efficient Pooling**: Global Average Pooling instead of fully-connected layers

### Architecture Details

| Layer | Configuration | Output Shape | Parameters |
|-------|---------------|--------------|------------|
| **Input** | Log-mel spectrogram | (1, 128, 63) | - |
| **Initial Conv** | 3×3, stride=2, out=16 | (16, 64, 32) | 448 |
| **Stage 1** | 2× InvRes (expand=1, out=16, stride=1) | (16, 64, 32) | 2,752 |
| **Stage 2** | 2× InvRes (expand=4, out=24, stride=2) | (24, 32, 16) | 8,256 |
| **Stage 3** | 3× InvRes (expand=4, out=48, stride=2) | (48, 16, 8) | 36,864 |
| **Stage 4** | 2× InvRes (expand=4, out=56, stride=2) | (56, 8, 4) | 51,072 |
| **Final Conv** | 1×1, out=128 | (128, 8, 4) | 7,296 |
| **GAP + Dropout** | p=0.2 | (128,) | - |
| **Classifier** | Linear 128→5 | (5,) | 645 |
| **Total** | - | - | **125,845** |

**Model Complexity**:
- Total params: 125,845
- Non-zero params: 122,128 (≤ 128K ✅)
- Size (INT8): 119.3 KB (≤ 128 KB ✅)
- MACs: 21.06M (≤ 30M ✅)

---

## 🎵 Audio Feature Pipeline

| Parameter | Value |
|-----------|-------|
| Original sample rate | 44,100 Hz |
| Resampled to | 32,000 Hz |
| n_fft | 4096 |
| win_length | 3072 |
| hop_length | 512 |
| n_mels | 128 |
| f_min / f_max | 0 / 16,000 Hz |
| Log transform | log(mel + 1e-5) |
| **Output shape** | **(1, 128, 63)** |

Mel spectrograms are computed **on-the-fly** during training via `MelSpectrogramTransform`.

---

## 🚀 Training Techniques

### Data Augmentation

1. **TimeRolling**: Circular shift along time axis (simulates start-time variation)
2. **SpecAugment**: Time + frequency masking on mel spectrograms
   - Time masks: 2 masks, max 20 frames
   - Freq masks: 2 masks, max 20 bins
3. **Mixup**: Linear interpolation of samples (β=0.3)
   - Applied to both spectrograms and labels
   - 50% probability per batch
4. **FreqMixStyle**: Frequency-domain style mixing for device robustness
   - Mixes statistics across frequency bins
   - Helps generalize across real/simulated devices

### Optimization

- **Optimizer**: AdamW (lr=1e-3, weight_decay=0.01)
- **Scheduler**: Cosine annealing with 5-epoch linear warmup
  - Warmup: 0 → 1e-3 (epochs 0-5)
  - Cosine decay: 1e-3 → 1e-6 (epochs 5-150)
- **Label Smoothing**: 0.1 (prevents overconfident predictions)
- **Gradient Clipping**: max_norm=1.0 (stabilizes training)
- **Batch Size**: 64

### Knowledge Distillation (Optional)

- **Teacher**: PaSST (Patchout faSt Spectrogram Transformer)
  - AudioSet-pretrained, fine-tuned on ASC data
  - Head replaced with 5-class Linear layer
- **KD Loss**: `α * CE(student, hard) + (1-α) * T² * KL(student_soft, teacher_soft)`
  - α=0.1 (90% weight on soft labels)
  - Temperature T=3.0
- **Expected gain**: +3-8% macro accuracy over hard-label baseline

---

## 📊 Training Results

### Baseline Run (Hard Labels Only)

**Configuration**:
- Split: 100% training data
- Epochs: 150
- Augmentations: SpecAugment, Mixup, TimeRolling, FreqMixStyle
- Knowledge Distillation: ❌ Disabled

**Results**:
```
Best Checkpoint: Epoch 133
Macro Accuracy:  75.84%
Overall Accuracy: 75.84%

Per-class accuracy:
  airport             : 72.73%
  metro_station       : 64.43%
  park                : 83.03%
  shopping_mall       : 72.57%
  street_traffic      : 82.14%

Per-device accuracy:
  a (real)       : 79.78%
  b (real)       : 60.31%
  c (real)       : 68.99%
  s1 (simulated) : 65.82%
  s2 (simulated) : 64.43%
  s3 (simulated) : 69.69%
  s4 (simulated) : 69.56%
  s5 (simulated) : 71.00%
  s6 (simulated) : 65.43%
```

**Observations**:
- ✅ Model converged well, achieving 75.84% macro accuracy
- ⚠️ Performance degraded after epoch 133 (LR too low → 74.98% at epoch 150)
- 📉 Device B (real) underperforms significantly (60.31%)
- 📉 Metro station class is weakest (64.43%)
- 📈 Park and street traffic classes perform best (>82%)

**Next Steps**:
1. Train for 120-130 epochs (avoid LR decay tail)
2. Enable knowledge distillation (+3-8% expected)
3. Test low-resource splits (5%, 10%, 25%)
4. Investigate Device B underperformance

---

## 🛠️ Setup & Usage

### Installation

```bash
# Clone repository
git clone <repo-url>
cd asc

# Install dependencies (Python 3.12 recommended)
pip install torch torchaudio hear21passt thop pandas pyyaml scikit-learn tensorboard
```

### Dataset Preparation

1. **Download dataset** from [Zenodo (record 6337421)](https://zenodo.org/record/6337421)
   - Download all zip files for the 5 target classes

2. **Extract dataset**:
   ```bash
   bash scripts/extract_dataset.sh
   ```

3. **Generate train/test splits**:
   ```bash
   python3 scripts/generate_splits.py
   ```

### Training

**Baseline training (hard labels)**:
```bash
# Default: 150 epochs, 100% split
python3 train.py

# Custom experiment name
python3 train.py logging.experiment_name=baseline_100split

# Override hyperparameters
python3 train.py training.lr=0.0005 training.epochs=120

# Low-resource split
python3 train.py data.split=25 logging.experiment_name=baseline_25split
```

**Training with Knowledge Distillation**:
```bash
# 1. Fine-tune PaSST teacher (see scripts/generate_teacher_logits.py)
python3 scripts/generate_teacher_logits.py

# 2. Train student with KD
python3 train.py kd.enabled=true logging.experiment_name=kd_100split
```

**Resume training**:
```bash
python3 train.py --resume experiments/baseline_100split/epoch_100.pt \
                 logging.experiment_name=baseline_100split
```

### Evaluation

```bash
# Evaluate on test set
python3 evaluate.py --checkpoint experiments/baseline_100split/best.pt

# Generate submission CSV
python3 evaluate.py --checkpoint experiments/baseline_100split/best.pt \
                    --submission output.csv
```

### TensorBoard Monitoring

```bash
tensorboard --logdir experiments/baseline_100split/tb
```

---

## 📁 Experiment Organization

Each training run creates a **separate folder** in `experiments/`:

```bash
# Specify experiment name via CLI
python3 train.py logging.experiment_name=my_experiment_name

# Or edit configs/default.yaml:
logging:
  experiment_name: "my_experiment_name"
```

**Folder structure**:
```
experiments/
└── my_experiment_name/
    ├── best.pt          # Best checkpoint (by validation macro accuracy)
    ├── last.pt          # Final epoch checkpoint
    ├── epoch_*.pt       # Periodic checkpoints (every 10 epochs by default)
    └── tb/              # TensorBoard logs
```

**Checkpoints contain**:
- Model weights (`model_state_dict`)
- Optimizer state (`optimizer_state_dict`)
- Scheduler state (`scheduler_state_dict`)
- Epoch number (`epoch`)
- Best accuracy (`best_acc`)

---

## 🔧 Model Compression

### Pruning (Optional)

```python
from src.compression.pruning import global_magnitude_prune

# Prune to target non-zero params (e.g., 120K)
pruned_model = global_magnitude_prune(model, target_nonzero=120_000)

# Fine-tune for 20 epochs after pruning
```

### Quantization

```python
from src.compression.quantization import quantize_model_ptq

# Post-Training Quantization to INT8
quantized_model = quantize_model_ptq(model, calibration_loader)
```

### Size Verification

```python
from src.compression.size_check import verify_constraints

constraints = verify_constraints(model)
# Returns: total_params, nonzero_params, size_kb, macs, status
```

---

## 📝 Configuration

All hyperparameters are in `configs/default.yaml`. Override via CLI:

```bash
# Examples
python3 train.py training.lr=0.001
python3 train.py training.batch_size=128 training.epochs=200
python3 train.py kd.enabled=true kd.alpha=0.2 kd.temperature=4.0
python3 train.py augmentations.mixup.enabled=false
```

**Key config sections**:
- `model`: Architecture (stages, channels, dropout)
- `data`: Dataset paths, splits, preprocessing
- `training`: Optimizer, LR, batch size, epochs
- `scheduler`: Warmup, cosine decay parameters
- `augmentations`: SpecAugment, Mixup, TimeRolling, FreqMixStyle
- `kd`: Knowledge distillation settings
- `logging`: Experiment name, TensorBoard, checkpoint frequency

---

## 🎓 References

- **DCASE 2024 Task 1**: [Low-Complexity ASC](http://dcase.community/challenge2024/task-low-complexity-acoustic-scene-classification)
- **PaSST**: [Efficient Training of Audio Transformers with Patchout](https://arxiv.org/abs/2110.05069)
- **MobileNetV2**: [Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- **SpecAugment**: [A Simple Data Augmentation Method](https://arxiv.org/abs/1904.08779)
- **Mixup**: [Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)

---

## 👤 Author

Jonathan
M3 Air MacBook, MPS device
Python 3.12
