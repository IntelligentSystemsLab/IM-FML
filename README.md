# IM-FML

IM-FML is a reinforcement learning-based incentive mechanism for federated meta-learning. It models interactions between a model publisher and learners as a two-stage Stackelberg game, using DDPG and MADDPG to learn payment and contribution strategies.

## Code Structure

```text
IM-FML/
├── main.py                     # Main entry point
├── algorithms/                 # Core learning algorithms
│   ├── ddpg.py                 # Publisher DDPG
│   └── maddpg/
│       ├── maddpg.py            # Multi-agent policy updates
│       ├── agent.py             # Learner agent
│       ├── networks.py          # Actor and critic networks
│       └── buffer.py            # Experience replay
├── baselines/                  # Comparison algorithms
│   ├── ddpg.py                 # Independent DDPG
│   ├── dqn.py                  # Deep Q-network
│   ├── ppo.py                  # Proximal policy optimization
│   └── random_greedy.py         # Publisher Random/Greedy strategies
├── environments/
│   └── game.py                 # Two-stage game environments
├── training/
│   ├── clients.py              # MADDPG learner training
│   └── publisher.py            # DDPG publisher training
├── utils/
│   ├── equilibrium.py          # Nash and Stackelberg equilibrium calculation
│   └── logging.py              # CSV logging
└── README.md
```

## Environment

- Python >= 3.9, < 3.12
- NumPy >= 1.26, < 2.0
- PyTorch >= 2.5
- TensorFlow >= 2.15, < 2.16
