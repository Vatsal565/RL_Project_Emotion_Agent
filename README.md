# MARL-EEG: Cooperative Multi-Agent Reinforcement Learning with Hyperbolic Prototypes for EEG-Based Emotion Recognition

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-Preprint-blue?style=flat-square&logo=arxiv)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![SEED-IV](https://img.shields.io/badge/Dataset-SEED--IV-orange?style=flat-square)](https://bcmi.sjtu.edu.cn/)

**Aksh Dharodiya · Miten Jatin Gandhi · Vatsal Bateriwala**

*Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat, India*

---

### 73.40% Accuracy on SEED-IV · +29.99% over Unsupervised SOTA · +9.71% over Best Supervised Baseline

</div>

---

## Overview

Contemporary EEG-based emotion recognition frameworks treat segment selection as a **single-agent** problem, ignoring the rich multi-frequency structure of cortical oscillations. **MARL-EEG** addresses this by deploying **five cooperative band-specialist agents** — one for each canonical EEG frequency band (δ, θ, α, β, γ) — that jointly identify emotionally salient temporal segments without ever requiring trial-level emotion labels during training.

<div align="center">

```
Raw EEG (62 ch) → Band Split → [δ-Agent | θ-Agent | α-Agent | β-Agent | γ-Agent]
                                         ↕ Gated Message Passing ↕
                                      Consensus Action → Key Segments
                                              ↓
                                    Poincaré Ball Prototypes → Reward
                                              ↓
                                    3-layer MLP → 4-class Emotion
```

</div>

---

## Key Contributions

| Component | What it does | Accuracy Gain |
|-----------|-------------|---------------|
| **Multi-Agent Decomposition** | 5 band-specialist GRU agents, one per frequency band | +14.71 pp |
| **Gated Communication** | Cross-band consensus via learned message passing (CTDE) | +5.62 pp |
| **Hyperbolic Prototypes** | Poincaré ball K-Means captures hierarchical emotion structure | +4.15 pp |
| **Band-Diversity Bonus** | Prevents collapsed consensus; forces agent specialisation | +2.26 pp |
| **NT-Xent Contrastive Loss** | Sharpens encoder robustness to EEG noise | +1.57 pp |

---

## Results

### Comparison with State-of-the-Art on SEED-IV (Subject-Independent LOOCV)

| Category | Method | Accuracy (%) | F1 (%) |
|----------|--------|:---:|:---:|
| Supervised | DDC | 63.69 | 60.91 |
| Supervised | DCORAL | 62.77 | 61.25 |
| Supervised | SVM | 58.23 | 46.21 |
| Supervised | DANN | 57.63 | 45.29 |
| Unsupervised | **Emotion Agent (SOTA)** | 43.41 | 29.75 |
| Unsupervised | TAS-Net | 39.72 | 32.24 |
| **Proposed** | **MARL-EEG (Ours)** | **73.40 ± 2.08** | **70.87** |

### Per-Emotion Accuracy

| Method | Happy | Neutral | Sad | Fear |
|--------|:---:|:---:|:---:|:---:|
| Emotion Agent | 73.3% | 53.8% | 57.9% | 77.9% |
| **MARL-EEG** | **77.5%** | **72.5%** | **71.1%** | **74.4%** |

### Ablation Study

```
Single Agent PPO         ██████████████░░░░░░░░░░░░░░░░  43.4%
+ 5 Band Agents          ████████████████████░░░░░░░░░░  58.1%
+ Gated Communication    ██████████████████████░░░░░░░░  63.7%
+ Hyperbolic K-Means     ████████████████████████░░░░░░  67.9%
+ Band Diversity Bonus   █████████████████████████░░░░░  70.2%
+ NT-Xent Loss           █████████████████████████▌░░░░  71.8%
Full MARL-EEG            ███████████████████████████░░░  73.4%
```

---

## Architecture

### EEG Feature Pipeline

```
Raw EEG (62 channels, 1000 Hz)
    └─► Bandpass Filter (×5 bands)
    └─► Differential Entropy: DE(c,f,t) = ½ ln(2πe σ²)
    └─► 310-dim vector per second  [62 channels × 5 bands]
    └─► Z-score normalisation (training partition stats)
```

**Frequency Bands:** δ (1–3 Hz) · θ (4–7 Hz) · α (8–13 Hz) · β (14–30 Hz) · γ (31–50 Hz)

### Band-Specialist Agent (per agent)

```
b_t^(i) ∈ ℝ^62
  → LayerNorm(GELU(W_i · b)) ∈ ℝ^128       [Node Encoder]
  → 2-layer GRU (hidden=128)                 [Temporal Encoder]
  → tanh(W_m · h) ∈ ℝ^32                    [Message Encoder]
  → Gated Aggregation with peer messages     [Cross-band Fusion]
  → Actor Head → π(a | h̃) over {0,1}        [Accept/Reject]
  → proj_B(W_H · h̃) ∈ 𝔹^64                 [Hyperbolic Projection]
```

### Centralised Joint Critic (training only)

```
s_t = [h̃^(1); ...; h̃^(5); m^(1); ...; m^(5)] ∈ ℝ^800
V(s_t; φ) = W_3 GELU(W_2 GELU(W_1 s_t))
```

### Reward Function

```
r_t (select) = 0.55 · R_center + 0.35 · R_ii + R_div + 0.05 · 𝟙[a_{t-1}=1]
r_t (reject) = -0.2 · R_center
r_reg        = -0.1 · (α̂_t - 0.4)²        [keeps top-40% selection ratio]

where:
  R_center = 1 / (1 + d_H(z̄_t, μ_k))       [geodesic distance to prototype]
  R_ii     = exp(-Intra / (Inter + ε))       [inter/intra cluster separation]
  R_div    = 0.1 · Var({p^(i)_t}_{i=1}^5)  [band-diversity bonus]
```

---

## Getting Started

### Prerequisites

```bash
python >= 3.9
torch >= 2.0
geoopt          # Poincaré ball operations
numpy
scikit-learn
```

### Installation

```bash
git clone https://github.com/<your-username>/MARL-EEG.git
cd MARL-EEG
pip install -r requirements.txt
```

### Dataset

Download the **SEED-IV** dataset from the [BCMI Lab](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html). Place the preprocessed DE features under:

```
data/
└── SEED-IV/
    ├── eeg_feature_smooth/
    │   ├── 1/   # session 1
    │   ├── 2/   # session 2
    │   └── 3/   # session 3
    └── channel_order.txt
```

### Code Implementation

```bash
# Full MARL-EEG (subject-independent LOOCV)
python marl_eeg_emotion.py
```

---

## Hyperparameters

| Parameter | Value | Parameter | Value |
|-----------|:-----:|-----------|:-----:|
| GRU hidden `d_h` | 128 | Message dim `d_m` | 32 |
| Hyperbolic dim `d_H` | 64 | Curvature `c` | 1.0 |
| PPO clip ε | 0.2 | Entropy coef η_e | 0.01 |
| GAE γ | 0.99 | GAE λ | 0.95 |
| Actor LR | 3×10⁻⁴ | Critic LR | 1×10⁻³ |
| Key ratio α* | 0.40 | NT-Xent τ | 0.07 |
| Diversity weight λ_div | 0.1 | Contrastive weight λ_c | 0.3 |
| Episodes | 2000 | Warmup | 100 ep |

---

## Method Details

### Why Hyperbolic Space?

Euclidean K-Means assumes flat geometry, which **distorts hierarchical emotional relationships**. Emotions form a natural hierarchy (e.g., Negative → Sad/Fear → intensity levels). The Poincaré ball's exponentially growing capacity near the boundary allows broad categories to sit near the centre while specific sub-emotions occupy the boundary — exactly matching this tree-like structure.

```
Euclidean:  polynomial volume growth → crowded embeddings
Hyperbolic: exponential volume growth → natural hierarchy
```

### Why CTDE (Centralised Training, Decentralised Execution)?

- **Training:** The joint critic sees all 5 agents simultaneously → solves the cooperative credit-assignment problem with low-variance advantage estimates
- **Inference:** Only actor networks are active → each agent uses its own band + gated peer messages → **privacy-preserving, no shared raw data**

### Hyperbolic K-Means Algorithm

```
Input: Training DE features projected to 𝔹^64_c
1. Assign each point z_i to nearest prototype: k_i = argmin_k d_H(z_i, μ_k)
2. Update via Fréchet mean: μ_k ← exp_0(mean(log_0(z_i)) for i ∈ C_k)
3. Repeat until convergence
Output: Prototypes {μ_k, σ²_k} for k ∈ {Happy, Neutral, Sad, Fear}
```

---

## Training Dynamics

MARL-EEG converges faster and to a significantly higher reward plateau compared to single-agent PPO:

- **Inter-agent communication** accelerates convergence by sharing sparse reward signals across bands
- **Band-diversity bonus** prevents degenerate solutions where all agents collapse to identical behaviour
- **NT-Xent auxiliary loss** (every 20 episodes) independently sharpens the encoder against EEG noise

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{dharodiya2026marleeg,
  title   = {Cooperative Multi-Agent Reinforcement Learning with Hyperbolic Prototypes
             for Continuous EEG-Based Emotion Recognition on SEED-IV},
  author  = {Dharodiya, Aksh and Gandhi, Miten Jatin and Bateriwala, Vatsal},
  journal = {Preprint},
  year    = {2026},
  note    = {Department of Artificial Intelligence, SVNIT Surat}
}
```

---

## Acknowledgements

- SEED-IV dataset provided by [BCMI Lab, Shanghai Jiao Tong University](https://bcmi.sjtu.edu.cn/)
- Hyperbolic geometry operations built on [geoopt](https://github.com/geoopt/geoopt)
- MAPPO implementation inspired by [Yu et al., NeurIPS 2022](https://arxiv.org/abs/2103.01955)
- Poincaré embeddings based on [Nickel & Kiela, NeurIPS 2017](https://arxiv.org/abs/1705.08039)

---

*National Institute of Technology, Surat (SVNIT) — Department of Artificial Intelligence*

---

<div align="center">
<sub>Built with ❤️ at SVNIT Surat · April 2026</sub>
</div>