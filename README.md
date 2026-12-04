# Acrobot DQN

> Deep Q-Network variants solving Gymnasium Acrobot-v1: baseline, Double DQN and Double + Dueling, compared on performance and stability.

![domain](https://img.shields.io/badge/domain-Reinforcement%20learning-0A66C2)
![status](https://img.shields.io/badge/status-portfolio-555)
![license](https://img.shields.io/badge/license-see%20LICENSE-blue)

**Domain:** Reinforcement learning · Academic  ·  **Topics:** `reinforcement-learning` `dqn` `gymnasium` `tensorflow`

---

## 1. Problem

Acrobot is a sparse-reward swing-up task; vanilla DQN is unstable on it.

## 2. Approach

Three variants with keras-rl2, compared over 10 test episodes. All three beat the −100 target; Double DQN (128×128 MLP) is best and most stable (−70.7 mean).

## 3. Architecture

```mermaid
flowchart LR
  Env[Acrobot-v1] --> A[DQN agent]
  A --> P1[P1 baseline] & P2[P2 Double DQN] & P3[P3 Double + Dueling]
  P1 & P2 & P3 --> Ev[Test + stability comparison]
```

## 4. Key capabilities

- Three DQN variants
- Learning, stability and test plots
- Saved weights

## 5. Tech stack

Python 3.9 · TensorFlow 2.12 · keras-rl2 · Gymnasium

## 6. Quickstart

```bash
pip install -r requirements.txt
jupyter notebook acrobot_dqn.ipynb
```

## 7. Project structure

| Path | Purpose |
|---|---|
| `acrobot_dqn.ipynb` | Experiments |
| `*.h5f.*` | Trained weights |
| `docs/` | Assignment notes |

## 8. Design decisions

- Report stability, not just best score.

## 9. Status & data policy

Completed group coursework (Master's in AI, reinforcement learning).

This repository is **data-agnostic**: it contains no client data, personal data, credentials or proprietary
datasets. Inputs are supplied by the user at runtime and are never committed.

## 10. Author & license

Built by **[Álvaro Vaquero Serantes](https://github.com/alvarovaqueroserantes)** — physicist turned AI solutions
engineer (AI FDE · AI Engineer · AI Solutions Architect).

License: see LICENSE. Detailed legacy documentation: [`docs/overview.md`](docs/overview.md).
