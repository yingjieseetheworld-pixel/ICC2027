# GRU-Based Complex CSI Prediction and Multi-Agent PPO for Energy-Efficient Power Allocation in Downlink MIMO-NOMA

Official simulation codebase for **"GRU-Based Complex CSI Prediction and Multi-Agent PPO for Energy-Efficient Power Allocation in Downlink MIMO-NOMA"** (IEEE ICC 2027 submission).

## Overview

This repository implements an end-to-end, pure-NumPy/SciPy simulation framework combining:
1. **Downlink MIMO-NOMA System Model (`src/system_model/`)**: Jakes/Clarke Gauss-Markov AR(1) Rayleigh fading channel, fixed orthonormal DFT transmit beamforming, MRC receive combining, intra-cluster SIC decoding with residual interference on SIC failure, and energy efficiency (EE) evaluation.
2. **Causal Complex CSI Prediction (`src/csi_prediction/`)**: Complex-valued (real/imaginary split) GRU predictor (`L = 8` window) with Persistence, Linear AR(1), and Bayes-optimal causal Kalman/LMMSE baselines.
3. **Multi-Agent PPO Power Allocation (`src/mappo/`)**: Decentralized per-cluster actors with a centralized critic (CTDE) and log-scale sigmoid power projection with hard budget clipping guaranteeing monotonic EE saturation across transmit power budgets `P_max`.
4. **Classical & RL Baselines (`src/baselines/`)**: Equal Power Allocation (EPA), Fractional Transmit Power Allocation (FTPA), iterative Dinkelbach Fractional Programming (`scipy.optimize.minimize` L-BFGS-B), and Centralized PPO.

## Repository Structure

```text
.
├── src/
│   ├── system_model/       # SystemConfig, JakesMIMOChannel, DownlinkMIMONOMASystem
│   ├── csi_prediction/     # GRUComplexCSIPredictor, AR(1), Kalman/LMMSE, metrics
│   ├── mappo/              # MIMONOMAMultiAgentEnv, Actor/Critic, MAPPOAgent
│   ├── baselines/          # EPA, FTPA, Dinkelbach FP, Centralized PPO
│   └── integration/        # End-to-end GRU + MAPPO evaluation pipeline
├── scripts/
│   ├── verify_system_and_gru.py              # System model & GRU CSI verification
│   ├── train_mappo_perfect_csi.py            # MAPPO training
│   ├── train_centralized_ppo.py              # Centralized PPO training
│   ├── train_rl_per_pmax.py                  # Unified RL training script
│   ├── evaluate_phase5_integration.py        # End-to-end integration evaluation
│   ├── run_phase6_large_scale_experiments.py # 10-seed benchmark (Tables II–IV & Figs. 2–5)
│   └── print_phase6_summary.py               # Print formatted result summary
├── checkpoints/            # Pre-trained GRU, MAPPO, and Centralized PPO weights (.npz)
├── results/                # 10-seed statistical results (JSON) and paper figures (SVG/PDF)
├── tests/                  # Unit & integration tests (pytest)
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Quick Start & Reproducing Paper Results

### 1. Run Unit & Integration Tests
```bash
pytest -v
```

### 2. Reproduce 10-Seed Benchmark (Tables II, III, IV & Figures)
Using the included pre-trained checkpoints in `checkpoints/`:
```bash
python scripts/run_phase6_large_scale_experiments.py
python scripts/print_phase6_summary.py
```

### 3. Re-Train Models from Scratch (Optional)
```bash
python scripts/verify_system_and_gru.py
python scripts/train_rl_per_pmax.py
```

## Key Results Summary ($P_{\max} = 1.0\text{ W}$, $f_d = 30\text{ Hz}$, 10 Seeds)

| Method | EE (Mbit/J) | Sum Rate (Mbps) | QoS Outage (%) | SIC Success (%) | Runtime (ms/slot) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| EPA | 0.6484 | 2.355 | 100.00% | 0.00% | 0.004 |
| FTPA | 1.0526 | 3.823 | 63.40% | 75.10% | 0.096 |
| Dinkelbach FP + GRU | 7.4320 | 8.735 | 51.65% | 51.05% | 9.92 |
| Centralized PPO + GRU | 3.8036 | 4.333 | 57.75% | 60.05% | 0.38 |
| **Proposed: MAPPO + GRU** | **3.9228** | **4.573** | **57.45%** | **59.75%** | **0.46** |
| Oracle: MAPPO + Perfect CSI | 3.9578 | 4.617 | 56.50% | 61.10% | 0.50 |
