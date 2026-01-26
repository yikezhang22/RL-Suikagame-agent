# DQN Fruit Merger - Reinforcement Learning Project

A comprehensive reinforcement learning project that trains AI agents to play a fruit merging game (similar to Suika Game) using various deep RL algorithms. The project implements multiple approaches including DQN (with both MLP and CNN architectures), PPO, and Monte Carlo Search with real physics simulation.

## Project Overview

This project implements a physics-based fruit merging game where fruits fall and merge when two identical fruits collide. The goal is to train AI agents to strategically place fruits to maximize merges and achieve high scores. The game uses the `pymunk` physics engine for realistic collision detection and physics simulation.

### Game Mechanics

- **11 Fruit Types**: From small grapes (type 1) to large watermelon (type 11)
- **Merging System**: Two identical fruits merge into the next larger fruit
- **Scoring**: Each merge awards points based on fruit type; merging to watermelon (type 11) awards 100 points
- **Game Over**: Game ends when any fruit crosses the red warning line at the top
- **Action Space**: 16 discrete actions (horizontal positions to drop fruits)

## Features

- **Multiple RL Algorithms**:
  - **MLP-DQN**: Deep Q-Network with Multi-Layer Perceptron (PaddlePaddle)
  - **CNN-DQN**: Deep Q-Network with Convolutional Neural Network (PyTorch)
  - **PPO**: Proximal Policy Optimization (online training)
  - **MCS**: Monte Carlo Search with real physics simulation
  - **Behavioral Cloning**: Pretraining with expert demonstrations

- **Real Physics Simulation**: Uses `pymunk` for accurate 2D physics
- **Flexible Reward Systems**: Multiple reward calculation modes
- **Comprehensive Evaluation**: Built-in evaluation scripts and metrics
- **Visualization Tools**: Feature map visualization and gameplay recording
- **Interactive Play**: Human-playable GUI version

## Project Structure

```
RL-Suikagame-agent/
├── README.md                        # This file
└── DQN_FruitMerger-final/           # Main project directory
    ├── Game.py                      # Core game engine with physics
    ├── GameInterface.py             # RL environment interface
    ├── GameEvent.py                 # Event system for user input
    ├── PRNG.py                      # Custom pseudo-random number generator
    ├── render_utils.py              # Rendering utilities
    │
    ├── MLP_DQN.py                   # MLP-based DQN (PaddlePaddle)
    ├── CNN_DQN.py                   # CNN-based DQN (PyTorch)
    ├── online_PPO.py                # PPO training script
    ├── pretrain_bc.py               # Behavioral cloning pretraining
    ├── MCS_real_physics.py          # Monte Carlo Search agent
    │
    ├── AIPlay.py                    # PPO inference and video recording
    ├── InteractivePlay.py           # Human-playable GUI
    ├── evaluate_mcs_real_physics.py # MCS evaluation script
    │
    ├── resources/
    │   └── images/                  # Fruit sprites (01.png - 11.png)
    ├── model_path/                  # Saved model checkpoints
    ├── buffer/                      # Replay buffer saves
    └── visualization.ipynb          # Jupyter notebook for analysis
```

## Installation

### Dependencies

```bash
pip install numpy opencv-python pymunk torch paddlepaddle pandas
```

**Required packages:**
- `numpy` - Numerical computing
- `opencv-python` - Image processing and GUI
- `pymunk` - 2D physics engine
- `torch` - PyTorch for CNN-DQN and PPO
- `paddlepaddle` - PaddlePaddle for MLP-DQN
- `pandas` - Data logging and analysis

## Quick Start

First, navigate to the project directory:

```bash
cd DQN_FruitMerger-final
```

### 1. Interactive Play (Human)

Play the game yourself:

```bash
python InteractivePlay.py
```

**Controls:**
- **Left Click**: Drop fruit at mouse position
- **Mouse Move**: Preview fruit position
- **Right Click**: Save screenshot
- **Q or ESC**: Quit

### 2. Train MLP-DQN

Train a DQN agent with MLP architecture:

```bash
python MLP_DQN.py
```

**Configuration:**
- Training episodes: 5000
- Replay buffer size: 50,000
- Batch size: 32
- Learning rate: 0.001
- Models saved to: `model_path/MLP_DQN/`

### 3. Train CNN-DQN

Train a DQN agent with CNN architecture:

```bash
python CNN_DQN.py
```

**Features:**
- Convolutional layers for spatial feature extraction
- Batch normalization and dropout
- Validation set evaluation
- Best model checkpointing
- Models saved to: `model_path/CNN-DQN/`

### 4. Train PPO

Train a PPO agent:

```bash
python online_PPO.py
```

**Features:**
- Online policy gradient training
- Actor-Critic architecture
- Continuous policy updates

### 5. Evaluate MCS Agent

Run Monte Carlo Search evaluation:

```bash
python evaluate_mcs_real_physics.py
```

**Configuration:**
- 100 evaluation episodes
- 2-step lookahead search
- Real physics simulation

### 6. AI Playback

Watch a trained PPO agent play and record video:

```bash
python AIPlay.py
```

**Features:**
- Real-time gameplay visualization
- Feature map display
- Action highlighting
- Video recording to `ppo_playback.mp4`

## Algorithms

### Deep Q-Network (DQN)

**MLP-DQN** (`MLP_DQN.py`):
- 3 hidden layers (64 units each)
- Experience replay buffer
- Target network updates every 200 steps
- ε-greedy exploration with decay
- Reward mode: Simple (score delta only)

**CNN-DQN** (`CNN_DQN.py`):
- 3 convolutional layers (16→32→64 channels)
- Max pooling for dimensionality reduction
- Fully connected layers (256→128→16)
- Batch normalization and dropout
- Huber loss for robust training
- Gradient clipping

### Proximal Policy Optimization (PPO)

**Features:**
- Actor-Critic architecture
- Clipped objective function
- Generalized Advantage Estimation (GAE)
- Online learning (no replay buffer)

### Monte Carlo Search (MCS)

**Real Physics MCS** (`MCS_real_physics.py`):
- 2-step lookahead search
- Real physics simulation using pymunk
- Intelligent reward system:
  - Merge rewards
  - Position advantage rewards
  - Height penalties
- Safe action filtering
- Merge-prioritizing rollout policy

## Configuration

### Reward Modes

The `GameInterface` supports three reward calculation modes:

**Mode 1 - Comprehensive:**
- Merge reward: 2^fruit_type (exponential)
- Space penalty: -utilization × 10
- Height penalty: -height_ratio × 5
- Combo bonus: (combo-1) × 3
- Invalid action penalty: -current_fruit × 3

**Mode 2 - Simple (Default):**
- Score delta only (sparse but unbiased)

**Mode 3 - Balanced:**
- Merge reward: 2^fruit_type
- Space penalty: -utilization × 10
- Height penalty: -height_ratio × 5
- Combo bonus: (combo-1) × 3
- No invalid action penalty

### Hyperparameters

**MLP-DQN:**
```python
MEMORY_SIZE = 50000
MEMORY_WARMUP_SIZE = 5000
BATCH_SIZE = 32
LEARNING_RATE = 0.001
GAMMA = 0.99
UPDATE_TARGET_STEPS = 200
```

**CNN-DQN:**
```python
MEMORY_SIZE = 50000
MEMORY_WARMUP_SIZE = 5000
BATCH_SIZE = 32
LEARNING_RATE = 0.00005
GAMMA = 0.99
TARGET_UPDATE = 200
```

**MCS:**
```python
C_PUCT = 1.5
NUM_SIMULATIONS = 256
ROLLOUT_STEPS = 2
MERGE_REWARD = 100.0
POSITION_REWARD = 10.0
HEIGHT_PENALTY = 2.0
DEATH_PENALTY = 20000.0
```

## Evaluation

### Training Metrics

Both DQN implementations log:
- Episode scores
- Total rewards
- Epsilon (exploration rate)
- Training loss
- Validation scores (CNN-DQN)

Results are saved to CSV files:
- `DQN_FruitMerger-final/model_path/MLP-DQN/training_history.csv`
- `DQN_FruitMerger-final/model_path/CNN-DQN/training_history.csv`

### Evaluation Scripts

**MCS Evaluation:**
```bash
python evaluate_mcs_real_physics.py
```

Evaluates MCS agent on 100 episodes with fixed random seeds for reproducibility.

### Performance Comparison

Typical performance (after training):
- **Random Agent**: ~150-160 average score
- **MLP-DQN**: ~190-200 average score
- **CNN-DQN**: ~200-220 average score (with validation)
- **MCS**: Variable, depends on simulation budget

## Technical Details

### State Representation

The agent receives a 2-channel feature map (16×20 grid):
- **Channel 0**: Fruits smaller/equal to current fruit
- **Channel 1**: Fruits larger than current fruit

Each grid cell encodes the closest fruit's type relative to the current fruit type.

### Action Space

16 discrete actions corresponding to horizontal drop positions:
- Action 0: Leftmost position
- Action 15: Rightmost position
- Each action covers 18.75 pixels (300px width / 16)

### Physics Simulation

- **Engine**: pymunk (2D physics)
- **Gravity**: (0, 800) pixels/s²
- **Friction**: 0.6
- **Elasticity**: 0.3
- **Stability Check**: Maximum vertical velocity < 20 pixels/s

### Feature Extraction

The `get_features()` method:
1. Divides game area into 16×20 grid
2. For each grid cell, finds closest fruit
3. Encodes relative fruit type information
4. Returns (20, 16, 2) feature map

## File Descriptions

### Core Game Files

- **`Game.py`**: Core game engine with physics simulation, fruit management, rendering
- **`GameInterface.py`**: RL environment wrapper with reward calculation and feature extraction
- **`GameEvent.py`**: Event system for mouse/keyboard input
- **`PRNG.py`**: Custom PRNG for reproducible randomness
- **`render_utils.py`**: Image blending, text rendering utilities

### Training Scripts

- **`MLP_DQN.py`**: MLP-based DQN training (PaddlePaddle)
- **`CNN_DQN.py`**: CNN-based DQN training (PyTorch) with validation
- **`online_PPO.py`**: PPO online training
- **`pretrain_bc.py`**: Behavioral cloning pretraining

### Agent Implementations

- **`MCS_real_physics.py`**: Monte Carlo Search with real physics
- **`AIPlay.py`**: PPO inference and video recording

### Interactive Tools

- **`InteractivePlay.py`**: Human-playable GUI version
- **`evaluate_mcs_real_physics.py`**: MCS evaluation script
- **`visualization.ipynb`**: Jupyter notebook for analysis

## Visualization

### Feature Map Visualization

The project includes utilities to visualize the agent's state representation:
- Left half: Fruits smaller/equal to current
- Right half: Fruits larger than current
- Color intensity indicates fruit type difference

### Gameplay Recording

`AIPlay.py` records gameplay videos showing:
- Game state
- Feature maps
- Action highlights
- Score and reward information