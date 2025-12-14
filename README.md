# MCS Real Physics - Standalone Version

This is a standalone implementation of the MCS_real_physics (Monte Carlo Search with real physics) algorithm for the Watermelon Merge Game (Suika Game).

## 📁 File Structure

```
mcts_standalone/
├── mcs/
│   └── MCS_real_physics.py        # Core MCS algorithm (using real physics engine)
├── Game.py                         # Game core logic
├── GameInterface.py                # Game interface
├── PRNG.py                         # Pseudo-random number generator
├── GameEvent.py                    # Game events
├── render_utils.py                 # Rendering utilities
├── resources/                      # Image resources
│   └── images/                     # Fruit images
├── test_real_physics_mcs.py        # Test script
├── evaluate_mcs_real_physics.py    # Evaluation script
└── README.md                       # This file
```

## 🔧 Dependencies

```bash
pip3 install numpy pymunk opencv-python
```

Or:

```bash
pip3 install -r requirements.txt
```

## 🚀 Quick Start

### 1. Basic Test (50 steps)

```bash
cd /Users/ycy/Downloads/mcts_standalone
python3 test_real_physics_mcs.py
```

### 2. Full Evaluation (100 episodes)

```bash
python3 evaluate_mcs_real_physics.py
```

### 3. Custom Parameters

```bash
python3 test_real_physics_mcs.py --seed 888 --sims 100 --steps 200
```

Parameter descriptions:
- `--seed`: Random seed (default 888)
- `--sims`: MCS simulation count (default 50)
- `--steps`: Maximum game steps (default 50)

## 🧠 Algorithm Features

### MCS_real_physics Characteristics:

1. **Real Physics Engine**: Uses pymunk physics engine for simulation
2. **Intelligent Reward System**:
   - Merge reward: 100.0
   - Position advantage reward: 10.0
   - Height penalty: 2.0
   - Game over penalty: 20000.0

3. **MCS Parameters**:
   - Simulations per step: 256
   - Exploration-exploitation balance: C_PUCT = 1.5
   - Rollout steps: 2
   - Future steps: 5

4. **Physics Simulation Parameters**:
   - Physics steps per action: 160
   - Frames to wait for stability: 10

## 📊 Expected Performance

- Decision time per step: 2-5 seconds (depends on CPU)
- Average score: 200-400 points (within 50 steps)
- Simulation speed: ~50 rollouts/sec

## 🔍 Code Example

```python
from GameInterface import GameInterface
from mcs.MCS_real_physics import RealPhysicsMCSAgent
import numpy as np

# Create environment and agent
env = GameInterface()
agent = RealPhysicsMCSAgent(num_simulations=256)

# Reset game
env.reset(seed=888)

# First step random
action = np.random.randint(0, env.action_num)
feature, _, alive = env.next(action)

# Game loop
while alive:
    # MCS decision
    action = agent.predict(env)[0]

    # Execute action
    feature, reward, alive = env.next(action)

    print(f"Score: {env.game.score}")

print(f"Final Score: {env.game.score}")
```

## 🎯 Sample Output

```
======================================================================
Real Physics MCS Test
======================================================================
Configuration:
  Seed: 888
  Simulations: 50
  Max Steps: 50
======================================================================

Game starting...

  Step  5: Score= 45, Fruits=12, Time=10.3s
  Step 10: Score= 92, Fruits=15, Time=22.1s
  ...

======================================================================
Game Over!
======================================================================
Statistics:
  Final Score: 256
  Total Steps: 50
  Avg Score/Step: 5.12
  Total Time: 125.4s
  Avg Time/Step: 2.51s
======================================================================
```

## 📝 Notes

1. Algorithm uses real physics engine, slower but more accurate
2. Can speed up by reducing `num_simulations` parameter (lower quality)
3. Requires OpenCV for loading fruit image resources
4. Requires pymunk physics engine

## 🐛 Troubleshooting

**Problem: Cannot find image resources**
- Ensure `resources/images/` folder exists with 00.png - 10.png

**Problem: Too slow**
- Reduce simulation count: `RealPhysicsMCSAgent(num_simulations=50)`
- Reduce max steps: `--steps 20`

**Problem: ImportError**
- Check all dependencies installed: `pip3 install -r requirements.txt`

## 📄 License

MIT License
