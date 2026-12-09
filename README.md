# TFM — Continual Learning with SNNs for *steering* in simulated driving (Udacity)

A project to investigate **continual learning** (**CL**) in **Spiking Neural Networks** (**SNN**) applied to **steering angle regression** in the Udacity simulator.  
Stack: **PyTorch + snnTorch**, running locally on **Windows 11 Home/WSL2 + CUDA** or CPU.

> **Data**: organization and workflow in [`data/README.md`](data/README.md)
> **Notebooks**: how to prepare data, validate the pipeline and train → [`notebooks/README.md`](notebooks/README.md)
> **Simulator (real-time inference)**: see [`tools/README_sim.md`](tools/README_sim.md).

---

## 1) Requirements

- **Python 3.12** (recommended) and `pip`.
- Linux or **WSL2 (Ubuntu 24.04)** on Windows 11.
- NVIDIA GPU optional (recommended). Install the PyTorch *wheel* that matches your CUDA version.
- No compilation required (everything is in Python).

> On WSL2:
> - Make sure you have the latest **NVIDIA driver** installed on Windows.
> - Verify CUDA inside WSL2 with `nvidia-smi`.

---

## 2) Quick installation

```bash
# Clone the repo
git clone [https://github.com/cesarfg32/TFM_SNN.git](https://github.com/cesarfg32/TFM_SNN.git)
cd TFM_SNN

# Create and activate the project environment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install PyTorch for your GPU (example: CUDA 12.1)
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

# Remaining dependencies
pip install -r requirements.txt

# Environment check (versions, CUDA, GPU, structure)
python tools/check_env.py
```

---

## 3) Project organization
configs/
presets.yaml # declarative profiles (fast / std / accurate)

data/
raw/udacity/... # original data (see data/README.md)
processed/... # generated splits, balanced sets and H5 files

notebooks/
01_DATA_QC_PREP.ipynb # QC + normalization + splits (train/val/test) + tasks.json
01A_PREP_BALANCED.ipynb # (standalone) SPLITS + (optional) image balancing + EDA
02_ENCODE_OFFLINE.ipynb # (optional) offline spike encoding (HDF5)
03_TRAIN_CONTINUAL.ipynb# continual training (CL methods) + metrics/forgetting
03B_HPO_OPTUNA.ipynb # HPO with Optuna (composite objective)
04_RESULTS.ipynb # results aggregation and figures
99_SIM_INTEGRATION.ipynb# simulator integration (closed loop, online encoding)

outputs/
... # manifests and metrics per experiment

src/
datasets.py # Udacity CSV/H5 + augmentation + online balancing
models.py # ANN/SNN backbones
runner.py # continual orchestrator (task sequence)
utils.py # seeds, presets, factories

methods/ # Continual Learning (CL) methods
__init__.py
api.py # common interface (Strategy)
registry.py # registry by name (Factory)
composite.py # composition of compatible methods (Composite)
naive.py # sequential finetune (baseline)
ewc.py # Elastic Weight Consolidation
rehearsal.py # replay memory (buffer)
as_snn.py # Adaptive Synaptic Scaling
sa_snn.py # Sparse Selective Activation
sca_snn.py # Similarity-based Context-Aware
colanet.py # Columnar SNN

prep/
data_prep.py # QC + normalization + splits (sub-lap merging)
augment_offline.py # image balancing (generates real images per bin)
encode_offline.py # CSV → H5 (spikes)

tools/
prep_offline.py # CLI: SPLITS + (optional) image balancing + (optional) H5
encode_offline.py # CLI: CSV → H5 for one preset
encode_tasks.py # CLI: batch encoding according to presets
run_continual.py # CLI: continual training per preset
sim_drive.py # Simulator client (inference)
README_sim.md # Simulator integration guide

text

---

## 4) Workflow

### 4.1 RAW structure (multiple runs per circuit)

Place your Udacity simulator recordings like this (see `data/README.md` for more detail):
data/raw/udacity/circuito1/vuelta1/{driving_log.csv, IMG/}
data/raw/udacity/circuito1/vuelta2/{driving_log.csv, IMG/}
data/raw/udacity/circuito2/vuelta1/{driving_log.csv, IMG/}

text


- Each **circuit** (`circuito`) can have several **sub-laps** (`vuelta1`, `vuelta2`, …) that are **merged** during preparation to form a single set per circuit.

### 4.2 Data preparation

You have two options (choose one):

- **Option A (classic)** · `01_DATA_QC_PREP.ipynb`
Performs QC (Quality Control) and path normalization, sub-lap merging, stratification by steering bins, and generates:
  - `data/processed/<run>/{canonical,train,val,test}.csv`
  - `data/processed/tasks.json (task order, e.g. ["circuito1","circuito2"])`
- **Option B (recommended and standalone)** · `01A_PREP_BALANCED.ipynb`
Internally runs the **SPLITS** (equivalent to option A) and, in addition:
  - if you enable `prep.balance_offline.mode: images` in `presets.yaml`, it generates `train_balanced.csv` with real augmented images per bin and `tasks_balanced.json`,
  - produces a quick EDA (histograms/CSV per bin) for each circuit for the thesis report.

> You don't need to run `01_DATA_QC_PREP.ipynb` if you use `01A_PREP_BALANCED.ipynb`.

### 4.3 Event encoding (optional, offline)

- `02_ENCODE_OFFLINE.ipynb` converts the CSVs (images) to **offline spikes** (`.h5`) according to your preset (`encoder: rate/latency`, `T`, `gain`, size, grayscale/color).
- Useful for controlled comparisons and I/O debugging. For simulator integration, **online encoding** is used.

### 4.4 Continual training

- `03_TRAIN_CONTINUAL.ipynb` (or `tools/run_continual.py`) trains a **sequence of tasks** (e.g., `circuito1 → circuito2`) with the CL method selected in `configs/presets.yaml`.
- Planned/supported methods:
  - naive (sequential fine-tuning),
  - ewc (Elastic Weight Consolidation),
  - rehearsal (replay memory),
  - **SA-SNN, AS-SNN, SCA-SNN, CoLaNET** (bio-inspired).

> Saves per-task metrics and forgetting in `outputs/`.

### 4.5 Hyperparameter search (HPO)

- `03B_HPO_OPTUNA.ipynb` runs Optuna with a **composite objective** that minimizes final error and penalizes **relative forgetting**.
- It records the study (`sqlite`) and a CSV of trials.

### 4.6 Results and figures

- `04_RESULTS.ipynb` aggregates results (MAE/MSE per task, absolute/relative forgetting, boxplots per seed, etc.) and generates figures/tables for the thesis report.

### 4.7 Simulator integration

- `99_SIM_INTEGRATION.ipynb` guides closed-loop inference using **online encoding** and the `tools/sim_drive.py` client.
It checks latency/stability and aligns parameters with the preset (T, gain, size, grayscale/color).

---

## 5) Presets and configuration

File: `configs/presets.yaml`. Minimal example (current schema):

```yaml
# =====================
# TFM PRESETS — SNN/CL
# =====================

# ---- Base block (anchors) ----
defaults: &defaults
  model: &defaults_model
    name: pilotnet_snn
    img_w: 200
    img_h: 66
    to_gray: true

  data: &defaults_data
    # Encoding
    encoder: rate              # rate | latency | raw | image
    T: 10
    gain: 0.5
    use_offline_spikes: true   # offline H5
    encode_runtime: false      # only if use_offline_spikes=false

    # Reproducibility / performance
    seed: 42
    num_workers: 8
    prefetch_factor: 2
    pin_memory: true
    persistent_workers: true

    # Augmentations (light by default)
    aug_train: &aug_light
      prob_hflip: 0.5
      brightness: [0.9, 1.1]
      contrast:   [0.9, 1.1]
      saturation: [0.9, 1.1]
      hue:        [-0.03, 0.03]
      gamma: null
      noise_std: 0.0

    # Online balancing (disabled by default)
    balance_online: false
    balance_bins: 50
    balance_smooth_eps: 0.001

  # Split/prepare (offline)
  prep: &defaults_prep
    runs: ["circuito1", "circuito2"]  # or [] if you autodetect
    merge_subruns: true
    use_left_right: true
    steer_shift: 0.2
    bins: 50
    train: 0.70
    val: 0.15
    seed: 42
    # Offline image balancing (if your pipeline uses it)
    balance_offline:
      mode: images            # images | none
      target_per_bin: auto
      cap_per_bin: 12000
      aug:
        prob_hflip: 0.0       # ← disabled offline, photometric augmentations only
        brightness: [0.8, 1.2]
        contrast:   [0.8, 1.2]
        saturation: [0.8, 1.2]
        hue:        [-0.1, 0.1]
        gamma: null
        noise_std: 0.0
    tasks_file_name: tasks.json
    tasks_balanced_file_name: tasks_balanced.json
    use_balanced_tasks: true
    encode_h5: false   # (optional). Can be set to true in some presets.

  optim: &defaults_optim
    amp: true
    lr: 0.001
    epochs: 2
    es_patience: null
    es_min_delta: null
    batch_size: 64

  # >>> EWC by default in ALL presets (unless overridden) <<<
  continual: &defaults_continual
    method: ewc
    params:
      lam: 1.0e9
      fisher_batches: 1000

  naming: &defaults_naming
    tag: ""


# ---- Presets ----

fast:
  <<: *defaults
  data:
    <<: *defaults_data
    T: 10
  optim:
    <<: *defaults_optim
    epochs: 2
    batch_size: 64
  continual:
    <<: *defaults_continual
    # EWC inherited (lam/fisher already set above)
  prep:
    <<: *defaults_prep
    # e.g. bins: 40   # (optional, if you want fewer bins)

std:
  <<: *defaults
  data:
    <<: *defaults_data
    T: 16
  optim:
    <<: *defaults_optim
    lr: 5.0e-4
    epochs: 8
    batch_size: 56
    es_patience: 3
    es_min_delta: 1.0e-4
  continual:
    <<: *defaults_continual
    params:
      lam: 1.0e9
      fisher_batches: 1200
  prep:
    <<: *defaults_prep

accurate:
  <<: *defaults
  data:
    <<: *defaults_data
    T: 30
  optim:
    <<: *defaults_optim
    lr: 7.5e-4
    epochs: 20
    batch_size: 16
  continual:
    method: rehearsal+ewc
    params:
      buffer_size: 3000
      replay_ratio: 0.2
      lam: 1.0e9
      fisher_batches: 1500
  prep:
    <<: *defaults_prep
```

**Notes**

- `use_offline_spikes` and `encode_runtime` must not both be set to true.
- `01A_PREP_BALANCED.ipynb` respects `prep.runs` if defined; otherwise it **autodetects** circuits that have a `driving_log.csv` (in any subfolder).

---

## 6) Results (`outputs/`)

Each run creates a folder like:
outputs/
continual_fast_ewc_rate_model-PilotNetSNN_66x200_gray_seed_42/
task_1_circuito1/manifest.json
task_2_circuito2/manifest.json
continual_results.json # per-task metrics and forgetting

text

The training `manifest.json` stores:
- `train_loss` / `val_loss` history.
- Early stopping (if enabled in the runner/notebook).
- Timings and device.

---

## 7) Useful scripts (CLI)

- **Full prep (splits + image balancing + optional H5)**  
  ```bash
  python tools/prep_offline.py --preset fast --config configs/presets.yaml --encode
  ```

- **Continual training with a preset**  
  ```bash
  python tools/run_continual.py --preset fast --config configs/presets.yaml --tag prueba1
  ```

- **Batch H5 encoding according to presets**  
  ```bash
  python tools/encode_tasks.py --config configs/presets.yaml
  ```

- **Simulator inference** (after training and exporting `model_best.pt`)  
  ```bash
  python tools/sim_drive.py --host 127.0.0.1 --port 4567 --model-path <path_to_your_model.pt> \
    --model-name pilotnet_snn --img-w 200 --img-h 66 --to-gray \
    --encoder rate --T 10 --gain 0.5
  ```

More detail in [`tools/README_sim.md`](tools/README_sim.md).

---

## 8) Troubleshooting

- **CUDA not detected** → check your drivers and reinstall PyTorch with the correct *wheel*.
- **`FileNotFoundError: data/processed/tasks.json`** → run the preparation notebooks first.
- **OOM (insufficient VRAM)** → use the `fast` preset, reduce `batch_size` or `T`, and keep `amp: true`.
- **Wrong notebook kernel** → select the `.venv` interpreter in VS Code.
