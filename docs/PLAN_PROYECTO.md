# Project Plan: DQN on Acrobot-v1

> Course: MIAR — Reinforcement Learning  
> Environment: `Acrobot-v1` (Gymnasium Classic Control)  
> Algorithm: DQN via `keras-rl2`  
> Weight in final grade: 30%

---

## 1. What the project requires

The notebook requires three specific deliverables within a single file:

| # | What | Where in the notebook |
|---|-----|----------------------|
| 1 | Neural network acting as the Q-function | Cell "1. Implementación de la red neuronal" |
| 2 | Complete DQN solution + **at least 3 improvement proposals** tested | Cell "2. Implementación de la solución DQN" |
| 3 | Written justification + **at least 3 comparative plots** of the 3 proposals | Cell "3. Justificación…" |

The passing criterion is to achieve, in testing (10 episodes, fixed code in the last cell), a **mean reward above the threshold assigned to the group**. For Acrobot-v1, the standard reference in the literature is a mean of **> −100** points.

---

## 2. The environment: Acrobot-v1

### Physics of the problem

Acrobot is a robotic arm made of two chained links. The upper end is fixed; the lower link (the "free" one) must be raised above a target height. Only the **elbow** (middle joint) is actuated.

```
   (fijo)
     |
  eslabón 1  ← no actuado
     |
  codo  ← ACTUADO aquí
     |
  eslabón 2
     ↑
  (libre, hay que subirlo)
```

### Observation space — continuous Box(6,)

| Index | Variable | Range |
|--------|----------|-------|
| 0 | cos(θ₁) | [−1, 1] |
| 1 | sin(θ₁) | [−1, 1] |
| 2 | cos(θ₂) | [−1, 1] |
| 3 | sin(θ₂) | [−1, 1] |
| 4 | θ̇₁ (angular velocity of link 1) | [−4π, 4π] |
| 5 | θ̇₂ (angular velocity of link 2) | [−9π, 9π] |

**Initial state**: all values sampled uniformly from [−0.1, 0.1].

### Action space — Discrete(3)

| Action | Applied torque |
|--------|----------------|
| 0 | −1 |
| 1 | 0 |
| 2 | +1 |

### Reward and termination

- **Each step**: reward = −1
- **Successful termination**: the free end rises above the target height → reward = 0 on that step, episode ends
- **Truncation**: 500 steps without success → episode ends with −500 in the worst case
- **Practical goal**: solve the episode in ≤ 100 steps → mean ≥ −100 over 10 test episodes

---

## 3. Critical analysis of the example notebook

The notebook comes configured with Atari games (SpaceInvaders) in mind. There are **three mandatory adaptations** for Acrobot:

### 3.1 Remove `AtariProcessor`

The template's `AtariProcessor` resizes images to 84×84 pixels and normalizes pixels. Acrobot **has no image**: its observation consists of 6 floats. The processor must be removed, or replaced with a minimal one that passes the vector through unchanged (or performs range normalization if desired).

```python
# Procesador para Acrobot — mínimo necesario
class AcrobotProcessor(Processor):
    def process_state_batch(self, batch):
        return batch.astype('float32')

    def process_reward(self, reward):
        return reward  # No clippeamos: el rango [-1, 0] ya es pequeño
```

### 3.2 Remove `INPUT_SHAPE` and `WINDOW_LENGTH` (or use them judiciously)

`WINDOW_LENGTH = 4` in Atari gives the agent a memory of motion. In Acrobot the angular velocities are **already** part of the state, so `WINDOW_LENGTH = 1` is sufficient. Anyone who wants to experiment with larger windows can do so, but it is not necessary.

### 3.3 Neural network: MLP, not CNN

The template suggests `Convolution2D` because it processes images. Acrobot needs a **fully connected network (MLP)**. The input will have shape `(WINDOW_LENGTH, nb_observations)` → `Flatten` → `Dense` layers.

---

## 4. Recommended overall approach

### Philosophy behind the 3 proposals

The cleanest strategy is to define **one baseline proposal** and two **incremental extensions**, so that each one contributes something new and measurable. This makes comparison and justification easier.

```
Propuesta 1 (Baseline)  →  Propuesta 2 (+mejora A)  →  Propuesta 3 (+mejora B o A+B)
```

### Improvement dimensions available in keras-rl2

| Dimension | Parameter/option | Description |
|-----------|-----------------|-------------|
| Network architecture | Layers, neurons, activations | More capacity or regularization |
| Exploration policy | `EpsGreedyQPolicy`, fast/slow annealing | Exploration/exploitation trade-off |
| Replay buffer | `SequentialMemory(limit=...)` | How much experience it remembers |
| Double DQN | `enable_double_dqn=True` | Reduces Q overestimation |
| Dueling DQN | `enable_dueling_network=True` | Separate V(s) + A(s,a) architecture |
| Target update frequency | `target_model_update=...` | Training stability |
| Batch size | `batch_size=...` | Learning efficiency |
| Learning rate | Adam `lr=...` | Convergence speed |

---

## 5. Detailed implementation plan

### 5.1 Base configuration (shared by everyone)

```python
import gym
import numpy as np

ENV_NAME = 'Acrobot-v1'
env = gym.make(ENV_NAME)
np.random.seed(42)
env.seed(42)

nb_actions = env.action_space.n       # 3
nb_observations = env.observation_space.shape[0]  # 6
WINDOW_LENGTH = 1
```

### 5.2 Neural network — Cell 1

Recommended starting design (can be adjusted in each proposal):

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Activation

def build_model(nb_observations, nb_actions, hidden_units=[64, 64], activation='relu'):
    model = Sequential()
    model.add(Flatten(input_shape=(WINDOW_LENGTH, nb_observations)))
    for units in hidden_units:
        model.add(Dense(units))
        model.add(Activation(activation))
    model.add(Dense(nb_actions))
    model.add(Activation('linear'))
    return model
```

Useful variations for the proposals:
- `[64, 64]` → baseline
- `[128, 128]` → greater capacity
- `[64, 64, 64]` → greater depth
- Add `Dropout(0.1)` between layers → regularization

### 5.3 The 3 DQN proposals — Cell 2

#### Proposal 1: Baseline DQN

Standard implementation, conservative values:

```python
from rl.agents.dqn import DQNAgent
from rl.policy import LinearAnnealedPolicy, EpsGreedyQPolicy
from rl.memory import SequentialMemory
from tensorflow.keras.optimizers import Adam

# Configuración
MEMORY_SIZE = 50_000
NB_STEPS_WARMUP = 1_000
TARGET_MODEL_UPDATE = 1e-2
NB_STEPS_TRAINING = 200_000
BATCH_SIZE = 32

model_p1 = build_model(nb_observations, nb_actions, [64, 64])

memory_p1 = SequentialMemory(limit=MEMORY_SIZE, window_length=WINDOW_LENGTH)
policy_p1 = LinearAnnealedPolicy(
    EpsGreedyQPolicy(),
    attr='eps', value_max=1.0, value_min=0.1,
    value_test=0.05, nb_steps=150_000
)

dqn_p1 = DQNAgent(
    model=model_p1,
    nb_actions=nb_actions,
    memory=memory_p1,
    nb_steps_warmup=NB_STEPS_WARMUP,
    target_model_update=TARGET_MODEL_UPDATE,
    policy=policy_p1,
    batch_size=BATCH_SIZE,
    processor=AcrobotProcessor()
)
dqn_p1.compile(Adam(lr=1e-3), metrics=['mae'])

history_p1 = dqn_p1.fit(env, nb_steps=NB_STEPS_TRAINING, visualize=False, verbose=1)
dqn_p1.save_weights('dqn_acrobot_p1.h5f', overwrite=True)
```

#### Proposal 2: Double DQN + more aggressive exploration

Enables Double DQN (reduces overestimation) and explores further before converging:

```python
model_p2 = build_model(nb_observations, nb_actions, [128, 128])

memory_p2 = SequentialMemory(limit=100_000, window_length=WINDOW_LENGTH)
policy_p2 = LinearAnnealedPolicy(
    EpsGreedyQPolicy(),
    attr='eps', value_max=1.0, value_min=0.05,
    value_test=0.01, nb_steps=180_000
)

dqn_p2 = DQNAgent(
    model=model_p2,
    nb_actions=nb_actions,
    memory=memory_p2,
    nb_steps_warmup=2_000,
    target_model_update=500,   # update duro cada 500 pasos (vs suave en p1)
    policy=policy_p2,
    batch_size=64,
    enable_double_dqn=True,    # ← NOVEDAD
    processor=AcrobotProcessor()
)
dqn_p2.compile(Adam(lr=5e-4), metrics=['mae'])

history_p2 = dqn_p2.fit(env, nb_steps=NB_STEPS_TRAINING, visualize=False, verbose=1)
dqn_p2.save_weights('dqn_acrobot_p2.h5f', overwrite=True)
```

#### Proposal 3: Double + Dueling DQN (combined proposal)

Combines the two best-known improvements of the DQN family:

```python
model_p3 = build_model(nb_observations, nb_actions, [64, 64, 64])

memory_p3 = SequentialMemory(limit=100_000, window_length=WINDOW_LENGTH)
policy_p3 = LinearAnnealedPolicy(
    EpsGreedyQPolicy(),
    attr='eps', value_max=1.0, value_min=0.05,
    value_test=0.01, nb_steps=160_000
)

dqn_p3 = DQNAgent(
    model=model_p3,
    nb_actions=nb_actions,
    memory=memory_p3,
    nb_steps_warmup=2_000,
    target_model_update=500,
    policy=policy_p3,
    batch_size=64,
    enable_double_dqn=True,      # ← de propuesta 2
    enable_dueling_network=True, # ← NOVEDAD
    processor=AcrobotProcessor()
)
dqn_p3.compile(Adam(lr=5e-4), metrics=['mae'])

history_p3 = dqn_p3.fit(env, nb_steps=NB_STEPS_TRAINING, visualize=False, verbose=1)
dqn_p3.save_weights('dqn_acrobot_p3.h5f', overwrite=True)
```

### 5.4 The 3 plots — Cell 3 (justification)

**Plot 1 — Cumulative reward per episode (learning curve)**

```python
import matplotlib.pyplot as plt

def smooth(data, window=20):
    return np.convolve(data, np.ones(window)/window, mode='valid')

rewards_p1 = history_p1.history['episode_reward']
rewards_p2 = history_p2.history['episode_reward']
rewards_p3 = history_p3.history['episode_reward']

plt.figure(figsize=(12, 4))
plt.plot(smooth(rewards_p1), label='P1: DQN baseline')
plt.plot(smooth(rewards_p2), label='P2: Double DQN')
plt.plot(smooth(rewards_p3), label='P3: Double + Dueling')
plt.axhline(-100, color='red', linestyle='--', label='Umbral objetivo')
plt.xlabel('Episodio'); plt.ylabel('Recompensa (media móvil 20)')
plt.title('Curvas de aprendizaje'); plt.legend(); plt.tight_layout()
plt.savefig('grafica_aprendizaje.png', dpi=150)
plt.show()
```

**Plot 2 — Mean reward over 50-episode windows**

```python
def rolling_mean(data, window=50):
    return [np.mean(data[max(0,i-window):i+1]) for i in range(len(data))]

plt.figure(figsize=(12, 4))
plt.plot(rolling_mean(rewards_p1), label='P1: Baseline')
plt.plot(rolling_mean(rewards_p2), label='P2: Double DQN')
plt.plot(rolling_mean(rewards_p3), label='P3: Double+Dueling')
plt.axhline(-100, color='red', linestyle='--', label='Umbral objetivo')
plt.xlabel('Episodio'); plt.ylabel('Media móvil 50 ep.')
plt.title('Estabilidad del aprendizaje'); plt.legend(); plt.tight_layout()
plt.savefig('grafica_estabilidad.png', dpi=150)
plt.show()
```

**Plot 3 — Comparison of test results (boxplot)**

```python
# Ejecutar test para cada propuesta
def run_test(dqn, weights_file, n_ep=10):
    dqn.load_weights(weights_file)
    results = dqn.test(env, nb_episodes=n_ep, visualize=False)
    return results.history['episode_reward']

test_p1 = run_test(dqn_p1, 'dqn_acrobot_p1.h5f')
test_p2 = run_test(dqn_p2, 'dqn_acrobot_p2.h5f')
test_p3 = run_test(dqn_p3, 'dqn_acrobot_p3.h5f')

fig, ax = plt.subplots(figsize=(7, 5))
ax.boxplot([test_p1, test_p2, test_p3],
           labels=['P1: Baseline', 'P2: Double DQN', 'P3: D+Dueling'])
ax.axhline(-100, color='red', linestyle='--', label='Umbral objetivo')
ax.set_ylabel('Recompensa en test'); ax.set_title('Comparativa en test (10 ep.)')
ax.legend(); plt.tight_layout()
plt.savefig('grafica_test.png', dpi=150)
plt.show()

print(f"P1 media test: {np.mean(test_p1):.1f}")
print(f"P2 media test: {np.mean(test_p2):.1f}")
print(f"P3 media test: {np.mean(test_p3):.1f}")
```

---

## 6. Division of work among 3 people

The key is that each person receives **weight files and history data** from the previous person, so they can work without waiting for training to finish on their own machine.

### Dependency flow

```
Persona A → [pesos p1.h5f, history_p1] → Persona B → [pesos p2.h5f + p3.h5f, historiales] → Persona C
```

---

### Person A — Foundations and Proposal 1

**Responsibility**: Set up the entire notebook skeleton and deliver the first working proposal.

**Tasks**:

1. **All of Part 1** — Configure the environment, install libraries, verify that `gym.make('Acrobot-v1')` works
2. **Imports cell** — Adapt the template imports (remove the Atari ones that do not apply, add what is needed)
3. **Base configuration cell** — Define `ENV_NAME`, `nb_actions`, `nb_observations`, `WINDOW_LENGTH`
4. **`AcrobotProcessor` class** — The minimal processor that replaces `AtariProcessor`
5. **Assignment Cell 1: Neural network** — Implement `build_model(...)` as a parametric function
6. **Assignment Cell 2: Proposal 1** — Implement and **run** the complete Baseline DQN
7. **Save**: `dqn_acrobot_p1.h5f` (final weights) + export `history_p1.history` as CSV or pickle

**Hands over to Person B**:
- The notebook with cells 1–2 (P1) filled in and executed
- File `dqn_acrobot_p1.h5f`
- File `history_p1.csv` (columns: `episode`, `episode_reward`, `loss`, `mae`)

**Estimated time**: mostly training (~1–2h of compute, ~30min of coding)

---

### Person B — Proposals 2 and 3

**Responsibility**: Implement and train the two improvement proposals.

**Input**: Receives Person A's notebook with P1 already working.

**Tasks**:

1. **Cell 2 continued: Proposal 2** — Double DQN with a larger network (`[128, 128]`) and hard target update. Run the full training
2. **Cell 2 continued: Proposal 3** — Double + Dueling DQN. Run the full training
3. **Save**: `dqn_acrobot_p2.h5f`, `dqn_acrobot_p3.h5f`, `history_p2.csv`, `history_p3.csv`
4. **Quick comparison table** — Add a markdown table with the hyperparameters of the 3 proposals (for Person C to use in the justification)

**Hands over to Person C**:
- Notebook with P1+P2+P3 implemented
- The 3 `.h5f` weight files
- The 3 `.csv` history files
- Hyperparameter table

**Estimated time**: ~2h of compute (two training runs), ~45min of coding

---

### Person C — Analysis, plots and justification

**Responsibility**: Wrap up the notebook with the full analysis.

**Input**: Receives the complete notebook + weights + CSVs from Person B.

**Tasks**:

1. **Load histories** — Read the 3 history CSVs without needing to retrain
2. **Plot 1** — Smoothed learning curves (reward per episode, moving average)
3. **Plot 2** — Stability (mean over a 50-episode window)
4. **Plot 3** — Boxplot of test results (load weights and call `dqn.test(...)`)
5. **Final test cell** — Run the notebook's fixed cell with the best model and copy the result
6. **Assignment Cell 3: Written justification** — Write up the full analysis:
   - Why each proposal was chosen and what was expected
   - What the curves show (convergence speed, stability, final value)
   - Comparison between proposals: Did Double DQN reduce Q overestimation? Did Dueling help in states with no clearly best action?
   - What would improve with more time (Prioritized Experience Replay, reward shaping, etc.)

**Hands over to the group**:
- Complete final notebook with all cells executed and results visible
- The 3 plots saved as PNG
- The `.zip` with the best model's weights for submission

**Estimated time**: ~1h (no training, only analysis and writing)

---

## 7. Summary table of the division of work

| | Person A | Person B | Person C |
|--|-----------|-----------|-----------|
| **Notebook cells** | All of Part 1 + Cell 1 + P1 of Cell 2 | P2 and P3 of Cell 2 | Plots + Cell 3 + Final test |
| **Writes code for** | Setup, MLP, Baseline DQN | Double DQN, Dueling DQN | Visualization, analysis |
| **Runs training** | Yes (P1) | Yes (P2 and P3) | No (10-episode test only) |
| **Blocked by** | No prerequisites | Waits for A's `.h5f` and CSVs | Waits for B's `.h5f` and CSVs |
| **Deliverable** | `h5f_p1` + `csv_p1` + notebook | `h5f_p2/p3` + `csv_p2/p3` + notebook | Final notebook + PNGs + ZIP |

---

## 8. Submission checklist

- [ ] Notebook with the 3 main cells filled in and with visible output
- [ ] At least 3 clearly differentiated DQN proposals, all executed
- [ ] At least 3 comparative plots (these can be the 3 from section 5.4)
- [ ] Final test cell executed with a mean ≥ the group's threshold
- [ ] Written justification that argues for the design decisions and discusses the results
- [ ] `.zip` with the notebook + weights of the best model (`.h5f`)
- [ ] Names of the 4 students in the first cell of the notebook

---

## 9. Important technical notes

**On training times**: 200,000 steps in Acrobot without a GPU take between 30 and 90 minutes depending on the hardware. Anyone without a GPU can reduce this to 100,000 steps, but the model may not converge. Using Google Colab with a GPU is recommended for training.

**On checkpoints**: keras-rl2 supports `ModelIntervalCheckpoint`. It is advisable to save every 50,000 steps in case the kernel dies:
```python
from rl.callbacks import ModelIntervalCheckpoint
callbacks = [ModelIntervalCheckpoint('checkpoint_p1_{step}.h5f', interval=50_000)]
dqn_p1.fit(..., callbacks=callbacks)
```

**On `env_name`**: The template's base configuration cell leaves `env_name` undefined. Person A must make sure that `env_name = 'Acrobot-v1'` appears **before** `gym.make(env_name)`.

**On Gymnasium vs gym**: The notebook installs `gym==0.17.3` (old). Using modern Gymnasium leads to incompatibilities with keras-rl2. Use the notebook's version to avoid problems.
