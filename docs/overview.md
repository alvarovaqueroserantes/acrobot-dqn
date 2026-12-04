# DQN on Acrobot-v1: Hands-on Project (MIAR · Reinforcement Learning)

Solving Gymnasium's **Acrobot-v1** environment with a **Deep Q-Network (DQN)** and comparing three variants of the algorithm. Project for the Reinforcement Learning course of the Master's in Artificial Intelligence (MIAR).

![Python](https://img.shields.io/badge/Python-3.9-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-orange)
![keras--rl2](https://img.shields.io/badge/keras--rl2-1.0.5-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Results

All three proposals clear the **−100** mean test reward threshold (the environment's target).

| Proposal | Architecture | DQN Improvement | Mean test reward (10 ep.) | Stability |
|----------|--------------|-----------------|:-------------------------:|-----------|
| **P1 – Baseline** | MLP 64×64 | — (soft update τ=0.01) | −77.0 | Medium |
| **P2 – Double DQN** ✅ | MLP 128×128 | Double DQN | **−70.7** | **High** |
| **P3 – Double + Dueling** | MLP 64×64×64 | Double + Dueling | −75.5 | Low |

> **Best model: P2 (Double DQN)** — best mean reward and the most stable behavior during training. Its weights are provided in `dqn_Acrobot-v1_weights.h5f`.

<p align="center">
  <img src="grafica_aprendizaje.png" width="80%"><br>
  <img src="grafica_estabilidad.png" width="80%"><br>
  <img src="grafica_test.png" width="45%">
</p>

---

## The Problem: Acrobot-v1

A two-link robotic arm with the upper end fixed. The lower link must be swung above a target height by applying torques at the middle joint.

- **Observation**: 6 continuous values — `cos(θ₁), sin(θ₁), cos(θ₂), sin(θ₂), θ̇₁, θ̇₂`
- **Actions**: 3 discrete — torque −1, 0 or +1
- **Reward**: −1 per step (0 upon reaching the goal) → the agent must solve it in as few steps as possible
- **Algorithm**: DQN (Deep Q-Network)

---

## Repository Structure

```
.
├── acrobot_dqn.ipynb   # Notebook principal (todo el desarrollo)
├── README.md
├── requirements.txt                   # Dependencias
├── dqn_Acrobot-v1_weights.h5f.*       # Pesos del mejor modelo (P2)
├── dqn_acrobot_p1/p2/p3.h5f.*         # Pesos de cada propuesta
├── rewards_p1/p2/p3.npy               # Histórico de recompensas por episodio
├── grafica_*.png                      # Gráficas comparativas
└── docs/
    ├── PLAN_PROYECTO.md               # Planificación y reparto de tareas
    └── plantilla_original.ipynb       # Plantilla original de la asignatura
```

---

## Requirements and Installation

The notebook **automatically detects the platform** and installs the appropriate dependencies (Mac Apple Silicon, Windows or Google Colab). Below is the **verified** setup for each case.

### Mac (Apple Silicon · M1/M2/M3/M4) — GPU via Metal

Latest TensorFlow version with native Keras 2 (compatible with `keras-rl2`):

```bash
# Crear entorno (requiere Miniforge/conda)
conda create -y --name miar_rl python=3.9
conda activate miar_rl

# Stack verificado
pip install "numpy<1.24" "protobuf<5"
pip install tensorflow-macos==2.12.0 tensorflow-metal==0.8.0
pip install gym==0.17.3 pyglet==1.5.0 Pillow==9.5.0 h5py matplotlib
pip install keras-rl2==1.0.5 --no-deps      # --no-deps evita romper la GPU

# Kernel de Jupyter
pip install ipykernel
python -m ipykernel install --user --name miar_rl --display-name "Python (miar_rl)"
```

> **Important:** `keras-rl2` is installed with `--no-deps`. Without that option it pulls in the generic `tensorflow` package, which installs a version incompatible with Keras 2 and breaks GPU acceleration.

### Windows — GPU via CUDA (without WSL2)

```bash
conda create -y --name miar_rl python=3.9
conda activate miar_rl
pip install tensorflow==2.10.0                 # última versión con GPU nativa en Windows
pip install gym==0.17.3 pyglet==1.5.0 h5py==3.1.0 Pillow==9.5.0 matplotlib
pip install keras-rl2==1.0.5 --no-deps
```

### Google Colab

Simply run the notebook's installation cell; it installs TensorFlow 2.18 + `tf-keras` and `keras-rl2`.

---

## How to Run

1. Open `acrobot_dqn.ipynb` in Jupyter or VS Code.
2. Select the kernel of the environment you created (**`Python (miar_rl)`** on Mac).
3. **Restart Kernel and Run All**.

The notebook is organized into three sections:

1. **Neural network and Proposal 1** — base configuration, MLP and baseline DQN.
2. **Proposals 2 and 3** — Double DQN and Double + Dueling.
3. **Analysis** — loading results, 3 comparison plots and final test.

> Retraining all three proposals (3 × 150,000 steps) takes ~30–60 min on a GPU. For a quick test, lower `nb_steps` to `20000` in the training cells. The analysis section works with the weights already included in the repo, with no need to retrain.

---

## The Three Proposals

| | Network | Target update | ε Policy | Optimizer |
|---|-----|---------------|------------|-------------|
| **P1** | 64×64 | Soft (τ=0.01) | 1.0 → 0.1 | Adam 1e-3 |
| **P2** | 128×128 | Hard (every 500) | 1.0 → 0.05 | Adam 5e-4 |
| **P3** | 64×64×64 | Hard (every 500) | 1.0 → 0.05 | Adam 5e-4 |

Seeds are set before each proposal to ensure a fair comparison (same initial conditions).

**Conclusion:** Double DQN (P2) clearly improves on the baseline. The Dueling architecture (P3) offers no advantage in this environment, since Acrobot has only 3 actions and the state value does not dominate over action selection.

---

## Authors

- Álvaro
- Compañero B
- Compañero C

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE).
