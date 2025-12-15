"""
CNN-based DQN for Suika Game (PyTorch version)

This script implements a Deep Q-Network (DQN) agent with a convolutional
neural network (CNN) as the function approximator for the Suika (fruit
merging) game.
"""
import os
import random
import collections
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from GameInterface import GameInterface

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
MEMORY_SIZE = 50000          # Replay buffer size
MEMORY_WARMUP_SIZE = 5000    # Steps before learning
BATCH_SIZE = 32              # Training batch size
LEARNING_RATE = 0.00005      # Adam learning rate
GAMMA = 0.99                 # Discount factor
TARGET_UPDATE = 200          # Target network update interval

OUTPUT_DIR = "model_path/CNN-DQN"
BUFFER_DIR = "buffer"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BUFFER_DIR, exist_ok=True)

class CNN_QNet(nn.Module):
    """
    CNN-based Q-Network for Suika Game

    Input:
        Tensor of shape (batch, 2, 20, 16), representing a 2-channel feature map.
    Output:
        Tensor of shape (batch, action_dim), representing Q-values for each action.
    """
    def __init__(self, action_dim=16):
        super(CNN_QNet, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # MaxPooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Calculate flattened dimension
        # After conv: (2, 20, 16)
        # After pool1: (16, 10, 8)
        # After pool2: (32, 5, 4)
        # After pool3: (64, 5, 4) → no pool
        # Flatten: 64 * 5 * 4 = 1280
        self.fc1 = nn.Linear(64 * 5 * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, action_dim)

        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # x shape: (batch, 2, 20, 16)

        # Conv block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)  # → (batch, 16, 10, 8)

        # Conv block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)  # → (batch, 32, 5, 4)

        # Conv block 3 (no pool to preserve info)
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)  # → (batch, 64, 5, 4)

        # Flatten
        x = x.reshape(x.size(0), -1)  # → (batch, 1280)

        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)  # → (batch, 16)

        return x

class ReplayMemory:
    """
    Replay buffer for experience replay.

    Stores transitions of the form:
    (state, action, reward, next_state, done)
    """
    def __init__(self, max_size=MEMORY_SIZE):
        self.buffer = collections.deque(maxlen=max_size)

    def push(self, state, action, reward, next_state, done):
        """Store a single transition in the buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Sample a batch of transitions from the buffer."""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to numpy arrays
        states = np.array(states, dtype=np.float32)      # (batch, 640)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)

class CNN_DQN_Agent:
    """
    DQN agent using a CNN-based Q-network.

    Handles action selection, learning from replay buffer,
    target network updates, and ε-greedy exploration.
    """
    def __init__(self, action_dim=16, learning_rate=LEARNING_RATE,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
        self.action_dim = action_dim
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Create policy and target Q-networks
        self.policy_net = CNN_QNet(action_dim).to(device)
        self.target_net = CNN_QNet(action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        self.global_step = 0
        self.target_update = TARGET_UPDATE

    def preprocess_state(self, state):
        """
        Convert raw environment state into CNN input format.
        Transforms:
            (640,) -> (1, 2, 20, 16)
            (batch, 640) -> (batch, 2, 20, 16)
        This function is shared by both training and inference.
        """
        if state.ndim == 1:  # Single state (640,)
            # (640,) -> (20, 16, 2)
            state = state.reshape(20, 16, 2)
            # (20, 16, 2) -> (2, 20, 16)
            state = np.transpose(state, (2, 0, 1))
            state = torch.FloatTensor(state).unsqueeze(0).to(device)  # Add batch dim
        else:  # Batch of states (batch, 640)
            # (batch, 640) -> (batch, 20, 16, 2)
            state = state.reshape(-1, 20, 16, 2)
            # (batch, 20, 16, 2) -> (batch, 2, 20, 16)
            state = np.transpose(state, (0, 3, 1, 2))
            state = torch.FloatTensor(state).to(device)

        return state

    def select_action(self, state, training=True):
        """
        Select an action using an ε-greedy policy.

        Args:
            state (np.ndarray): Environment state.
            training (bool): Whether exploration is enabled.

        Returns:
            action (int): Selected action index.
        """
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_tensor = self.preprocess_state(state)
            q_values = self.policy_net(state_tensor)
            action = q_values.argmax().item()

        return action

    def learn(self, memory, batch_size=BATCH_SIZE):
        """
        Perform one DQN update step using a batch sampled from replay memory.

        Includes:
        - Reward normalization
        - Target Q-value computation using target network
        - Huber loss
        - Gradient clipping
        """
        if len(memory) < batch_size:
            return None

        # Sample a batch from the replay buffer
        states, actions, rewards, next_states, dones = memory.sample(batch_size)

        # Preprocess states (batch, 640) -> (batch, 2, 20, 16)
        states = self.preprocess_state(states)
        next_states = self.preprocess_state(next_states)

        actions = torch.LongTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).to(device)
        dones = torch.FloatTensor(dones).to(device)

        # Normalize rewards to stabilize Q-values
        rewards = rewards / 100.0

        # Compute current Q-values
        q_values = self.policy_net(states)
        # Clip Q-values to a reasonable range
        q_values = torch.clamp(q_values, -10, 10)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_net(next_states)
            # Clip target network Q-values
            next_q_values = torch.clamp(next_q_values, -10, 10)
            next_q = next_q_values.max(1)[0]
            target_q = rewards + GAMMA * next_q * (1 - dones)
            # Clip target network Q-values
            target_q = torch.clamp(target_q, -10, 10)

        # Use Huber loss for robustness to outliers
        loss = F.smooth_l1_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # Periodically update target network
        self.global_step += 1
        if self.global_step % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def decay_epsilon(self):
        """
        Decay exploration rate ε according to exponential schedule.
        """
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path):
        """
        Save policy network, target network, optimizer state,
        and training metadata to disk.
        """
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'global_step': self.global_step
        }, path)
        print(f"Model saved to {path}")

    def load(self, path):
        """
        Load model parameters and training metadata from a checkpoint.
        """
        checkpoint = torch.load(path, map_location=device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.global_step = checkpoint['global_step']

def validate(env, agent, num_games=20, start_seed=9000):
    """
    Run evaluation on a fixed validation set.

    Args:
        env (GameInterface): Game environment.
        agent (CNN_DQN_Agent): Trained agent.
        num_games (int): Number of episodes.
        start_seed (int): Starting random seed.

    Returns:
        scores (list[int]): Validation scores.
    """
    agent.policy_net.eval()  # Evaluation mode
    scores = []

    for i in range(num_games):
        env.reset(seed=start_seed + i)
        action = random.randint(0, agent.action_dim - 1)
        state, _, alive = env.next(action)

        while alive:
            action = agent.select_action(state, training=False)  # Greedy policy
            state, _, alive = env.next(action)

        scores.append(env.game.score)

    agent.policy_net.train()  # Return to training mode
    return scores

def train_cnn_dqn(env, agent, memory, num_episodes=2000,
                  save_interval=500, model_dir="weights_cnn_dqn",
                  val_interval=100, val_games=20):
    """
    Train the CNN-DQN agent with periodic validation.

    Args:
        env (GameInterface): Training environment.
        agent (CNN_DQN_Agent): DQN agent.
        memory (ReplayMemory): Replay buffer.
        num_episodes (int): Number of episodes.
        save_interval (int): Checkpoint interval.
        model_dir (str): Model save directory.
        val_interval (int): Validation interval.
        val_games (int): Validation episodes.

    Returns:
        scores (list[int]): Training scores.
        losses (list[float]): Training losses.
        val_scores_history (list[float]): Validation scores.
    """
    model_dir = os.path.join(OUTPUT_DIR, "models")
    os.makedirs(model_dir, exist_ok=True)

    history_path = os.path.join(OUTPUT_DIR, "training_history.csv")
    print(f"[CNN-DQN] Current run folder: {OUTPUT_DIR}")

    print("="*60)
    print("Training CNN-DQN with Validation")
    print("="*60)
    print(f"Device: {device}")
    print(f"Episodes: {num_episodes}")
    print(f"Memory size: {MEMORY_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Validation interval: {val_interval}")
    print(f"Validation games: {val_games}")
    print("="*60)

    # Warm up replay buffer with random interactions
    print("\nWarming up replay buffer...")
    while len(memory) < MEMORY_WARMUP_SIZE:
        env.reset()
        action = random.randint(0, agent.action_dim - 1)
        state, _, alive = env.next(action)

        while alive:
            action = random.randint(0, agent.action_dim - 1)
            next_state, reward, alive = env.next(action)
            memory.push(state, action, reward, next_state, not alive)
            state = next_state

        if len(memory) % 500 == 0:
            print(f"  Buffer size: {len(memory)}/{MEMORY_WARMUP_SIZE}")

    print(f"Warmup complete! Buffer size: {len(memory)}\n")

    # Training loop
    scores = []
    losses = []
    val_scores_history = []

    # Training history to save
    history = {
        "episode": [],
        "reward": [],
        "epsilon": [],
    }

    best_val_score = 0
    best_episode = 0

    for episode in range(num_episodes):
        env.reset()
        action = random.randint(0, agent.action_dim - 1)
        state, _, alive = env.next(action)

        episode_reward = 0
        episode_loss = []
        steps = 0

        while alive:
            # Select action
            action = agent.select_action(state, training=True)
            # Take action
            next_state, reward, alive = env.next(action)
            # Store transition
            memory.push(state, action, reward, next_state, not alive)
            # Learn from replay buffer
            loss = agent.learn(memory)
            if loss is not None:
                episode_loss.append(loss)

            episode_reward += reward
            state = next_state
            steps += 1
        
        history["episode"].append(episode)
        history["reward"].append(episode_reward)
        history["epsilon"].append(agent.epsilon)

        # Decay epsilon
        agent.decay_epsilon()

        # Logging
        score = env.game.score
        scores.append(score)
        if episode_loss:
            losses.append(np.mean(episode_loss))

        # Print training progress
        if (episode + 1) % 50 == 0:
            avg_score = np.mean(scores[-50:])
            avg_loss = np.mean(losses[-50:]) if losses else 0
            print(f"Episode {episode+1:4d} | "
                  f"Train Score: {score:3d} | "
                  f"Avg Train: {avg_score:6.1f} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Steps: {steps:3d}")

        # Validation phase
        if (episode + 1) % val_interval == 0 and episode > 0:
            print(f"\n{'='*60}")
            print(f"VALIDATION SET Evaluation at Episode {episode+1}")
            print(f"{'='*60}")

            val_scores = validate(env, agent, num_games=val_games)
            avg_val_score = np.mean(val_scores)
            std_val_score = np.std(val_scores)
            val_scores_history.append(avg_val_score)

            # Get current training set score (recent 100 episodes average)
            recent_train_score = np.mean(scores[-100:]) if len(scores) >= 100 else np.mean(scores)

            print(f"Validation Set Score: {avg_val_score:.1f} ± {std_val_score:.1f}")
            print(f"   Range: Max={max(val_scores)}, Min={min(val_scores)}")
            print(f"Training Set Score (recent 100): {recent_train_score:.1f}")
            print(f"   Difference (Val - Train): {avg_val_score - recent_train_score:+.1f}")

            # Check if this is the best model so far
            if avg_val_score > best_val_score:
                best_val_score = avg_val_score
                best_episode = episode + 1

                # Save best model
                best_path = os.path.join(model_dir, "best_model.pth")
                agent.save(best_path)
                print(f"New best model! Val score: {avg_val_score:.1f}")
            print(f"{'='*60}\n")

        # Save checkpoint
        if (episode + 1) % save_interval == 0:
            save_path = os.path.join(model_dir, f"checkpoint_ep{episode+1}.pth")
            agent.save(save_path)

    # Save final model
    final_path = os.path.join(model_dir, "final_model.pth")
    agent.save(final_path)

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Total episodes: {episode + 1}")
    print(f"\nTRAINING SET Performance:")
    print(f"   Final score (last 100 episodes): {np.mean(scores[-100:]):.1f}")
    print(f"   Overall average: {np.mean(scores):.1f}")
    if val_scores_history:
        print(f"\nVALIDATION SET Performance:")
        print(f"   Best score: {best_val_score:.1f} at episode {best_episode}")
        print(f"   Final score: {val_scores_history[-1]:.1f}")
        print(f"   All validation scores: {[f'{s:.1f}' for s in val_scores_history]}")
    print("="*60)

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_path, index=False)
    print(f"[History] Saved to {history_path}")

    return scores, losses, val_scores_history

def test_cnn_dqn(env, agent, num_episodes=10, start_seed=1000):
    """
    Evaluate the agent on the test set.

    Args:
        env (GameInterface): Test environment.
        agent (CNN_DQN_Agent): Trained agent.
        num_episodes (int): Number of episodes.
        start_seed (int): Starting random seed.

    Returns:
        scores (list[int]): Test scores.
    """
    agent.policy_net.eval()
    scores = []

    print(f"Testing on {num_episodes} games (Test Set, seed {start_seed}-{start_seed+num_episodes-1})...")

    for episode in range(num_episodes):
        env.reset(seed=start_seed + episode)
        action = random.randint(0, agent.action_dim - 1)
        state, _, alive = env.next(action)

        while alive:
            action = agent.select_action(state, training=False)  # greedy policy
            state, _, alive = env.next(action)

        score = env.game.score
        scores.append(score)
        if (episode + 1) % 10 == 0:
            print(f"  Progress: {episode+1}/{num_episodes} games")

    print(f"\n{'='*60}")
    print(f"TEST SET Results ({num_episodes} games):")
    print(f"{'='*60}")
    print(f"  Mean Score: {np.mean(scores):.1f} ± {np.std(scores):.1f}")
    print(f"  Max Score:  {max(scores)}")
    print(f"  Min Score:  {min(scores)}")
    print(f"{'='*60}")

    return scores

if __name__ == "__main__":
    print("Initializing...")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")

    # Create environment and agent
    REWARD_MODE = 2
    env = GameInterface(reward_mode=REWARD_MODE)
    agent = CNN_DQN_Agent(action_dim=16)
    memory = ReplayMemory()

    # Test one step to confirm state shape
    env.reset()
    state, _, _ = env.next(0)
    print(f"GameInterface state shape: {state.shape}")
    print(f"After preprocessing: {agent.preprocess_state(state).shape}\n")

    # Training
    scores, losses, val_scores = train_cnn_dqn(
        env, agent, memory,
        num_episodes=5000,
    )

    torch.save(list(memory.buffer), os.path.join(BUFFER_DIR,'replay_buffer_final_cnn.pt'))
    print("[INFO] Final replay buffer saved.")

    # Final test set evaluation
    print("\n" + "="*60)
    print("Final Test Set Evaluation (Best Model)")
    print("="*60)
    agent.load('model_path/CNN-DQN/models/best_model.pth')
    print(f"Best model from episode with best validation score")
    test_cnn_dqn(env, agent, num_episodes=100)