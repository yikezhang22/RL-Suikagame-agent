"""
Online PPO for Suika Game (PyTorch version)

This script implements an online Proximal Policy Optimization (PPO) agent
with an Actor–Critic architecture, including GAE, clipped objective,
periodic evaluation, and comparison against a random baseline.
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import pandas as pd
from collections import deque
import typing
from GameInterface import GameInterface
from PRNG import PRNG

# Initialize RNGs with fixed seeds
eval_rng = PRNG()
eval_rng.seed("eval-seed")
final_rng = PRNG()
final_rng.seed("final-seed")

# Model initialization configuration

# Option 1: Train PPO from scratch
# BC_MODEL_PATH = None
# OUTPUT_DIR = "model_path/PPO/Default"

# Option 2: Initialize PPO with BC_MLP model parameters
# BC_MODEL_PATH = "model_path/BC/BC_pretrained_policy.pt"
# OUTPUT_DIR = "model_path/PPO/BC_MLP"

# Option 3: Initialize PPO with BC_CNN model parameters
BC_MODEL_PATH = "model_path/BC/BC_pretrained_policy_cnn.pt"
OUTPUT_DIR = "model_path/PPO/BC_CNN"

os.makedirs(OUTPUT_DIR, exist_ok=True)    # Create directory if not exists

# Training hyperparameters
NUM_EPISODES = 5000         # Total episodes to train
BATCH_SIZE = 2048           # Steps before PPO update
PPO_EPOCHS = 10             # Number of epochs per PPO update
MINI_BATCH_SIZE = 256       # Mini-batch size for stochastic gradient descent
LR = 1e-4                   # Learning rate
GAMMA = 0.99                # Discount factor for future rewards
LAMBDA = 0.95               # GAE smoothing parameter controlling bias–variance trade-off in advantage estimation
CLIP_EPS = 0.2              # Clipping threshold for PPO policy update to limit policy changes
ENTROPY_COEF = 0.01         # Weight of entropy bonus to encourage policy exploration
VALUE_COEF = 0.5            # Weight of value function loss in the total PPO objective
MAX_GRAD_NORM = 0.5         # Maximum norm for gradient clipping to stabilize training

# Evaluation
EVALUATE_EVERY = 100        # Evaluate every N episodes
NUM_EVAL_EPISODES = 100     # Run N episodes per evaluation
SAVE_EVERY = 100            # Save model every N episodes

# Game settings
MAX_STEPS_PER_EPISODE = 500     # Maximum steps in one episode

class RandomAgent:
    """Random agent for baseline comparison"""
    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def sample(self):
        return self.predict()

    def predict(self):
        return np.random.randint(0, self.action_dim)

class ActorCritic(nn.Module):
    """Actor-Critic Network for PPO"""
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)
        return logits, value
    
    def get_action(self, state: np.ndarray | list | torch.Tensor) -> tuple[int, float, float, float]:
        """Sample action during training"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            logits, value = self.forward(state_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
        return action.item(), log_prob.item(), value.item(), entropy.item()

    def get_act_eval(self, state: np.ndarray | list | torch.Tensor) -> int:
        """Get greedy action for evaluation"""
        with torch.no_grad():
            logits, _ = self.forward(torch.FloatTensor(state).unsqueeze(0))
            return torch.argmax(logits, dim=-1).item()

class RolloutBuffer:
    """Buffer for storing rollout data"""
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.alives = []

        self.returns = None
        self.advantages = None
        
    def add(self, state: np.ndarray, action: int, reward: float, value: float, log_prob: float, alive: bool) -> None:
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.alives.append(1.0 if alive else 0.0)
    
    def compute_returns_and_advantages(self, last_value: float, gamma: float, lambda_: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute returns and advantages using GAE"""
        rewards = np.array(self.rewards)
        values = np.array(self.values + [last_value])
        alives = np.array(self.alives)
        advantages = np.zeros_like(rewards)
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
                next_alive = 1
            else:
                next_value = values[t + 1]
                next_alive = alives[t]
            
            delta = rewards[t] + gamma * next_value * next_alive - values[t]
            gae = delta + gamma * lambda_ * next_alive * gae
            advantages[t] = gae
        
        returns = advantages + values[:-1]

        self.advantages = torch.tensor(advantages, dtype=torch.float32)
        self.returns = torch.tensor(returns, dtype=torch.float32)

        return returns, advantages
    
    def get(self) -> dict[str, torch.Tensor | None]:
        return {
            'states': torch.tensor(self.states, dtype=torch.float32),
            'actions': torch.tensor(self.actions, dtype=torch.long),
            'old_log_probs': torch.tensor(self.log_probs, dtype=torch.float32),
            'returns': self.returns,
            'advantages': self.advantages
        }
    
    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.alives.clear()

    def __len__(self) -> int:
        return len(self.states)

def ppo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer_data: dict[str, torch.Tensor],
    ppo_epochs: int,
    mini_batch_size: int,
    clip_eps: float,
    value_coef: float,
    entropy_coef: float,
    max_grad_norm: float
) -> dict[str, float]:
    """Perform PPO update"""
    states = buffer_data['states']
    actions = buffer_data['actions']
    old_log_probs = buffer_data['old_log_probs']
    returns = buffer_data['returns']
    advantages = buffer_data['advantages']
    
    # Normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    
    dataset_size = states.shape[0]
    indices = np.arange(dataset_size)
    
    update_metrics = {
        'actor_loss': [],
        'critic_loss': [],
        'entropy': [],
        'kl_div': [],
        'clip_frac': [],
        'total_loss': []
    }
    
    for _ in range(ppo_epochs):
        np.random.shuffle(indices)
        
        for start in range(0, dataset_size, mini_batch_size):
            end = min(start + mini_batch_size, dataset_size)
            
            mb_indices = indices[start:end]
            
            mb_states = states[mb_indices]
            mb_actions = actions[mb_indices]
            mb_old_log_probs = old_log_probs[mb_indices]
            mb_returns = returns[mb_indices]
            mb_advantages = advantages[mb_indices]
            
            # Forward pass
            logits, values = model(mb_states)
            dist = Categorical(logits=logits)
            log_probs = dist.log_prob(mb_actions)
            entropy = dist.entropy()
            
            # Actor loss (PPO clipped objective)
            ratio = torch.exp(log_probs - mb_old_log_probs)
            surr1 = ratio * mb_advantages
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * mb_advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            
            # Critic loss
            critic_loss = nn.MSELoss()(values, mb_returns)
            
            # Entropy bonus
            entropy_loss = -entropy.mean()
            
            # Total loss
            loss = actor_loss + value_coef * critic_loss + entropy_coef * entropy_loss
            
            # Optimization step
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            
            # Metrics
            with torch.no_grad():
                kl = (mb_old_log_probs - log_probs).mean()
                clip_frac = ((ratio < 1 - clip_eps) | (ratio > 1 + clip_eps)).float().mean()
            
            update_metrics['actor_loss'].append(actor_loss.item())
            update_metrics['critic_loss'].append(critic_loss.item())
            update_metrics['entropy'].append(entropy.mean().item())
            update_metrics['kl_div'].append(kl.item())
            update_metrics['clip_frac'].append(clip_frac.item())
            update_metrics['total_loss'].append(loss.item())
    
    return {k: np.mean(v) for k, v in update_metrics.items()}

def evaluate_RandomAgent(env: GameInterface, agent: RandomAgent, seed: int) -> typing.Tuple[float, float]:
    """Evaluate random agent on one episode"""
    env.reset(seed)
    init_rng = np.random.default_rng(seed)
    init_action = init_rng.integers(GameInterface.ACTION_NUM)
    _, reward, alive = env.next(init_action)
    rewards_sum = reward

    while alive:
        action = agent.predict()
        _, reward, alive = env.next(action)
        rewards_sum += reward

    return env.game.score, rewards_sum

def evaluate_ActorCritic(env: GameInterface, agent: ActorCritic, seed: int) -> typing.Tuple[float, float]:
    """Evaluate PPO agent on one episode (stochastic)"""
    env.reset(seed)
    init_rng = np.random.default_rng(seed)
    init_action = init_rng.integers(GameInterface.ACTION_NUM)
    feature, reward, alive = env.next(init_action)
    rewards_sum = reward

    while alive:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(feature).unsqueeze(0)
            logits, _ = agent(state_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample().item()

        feature, reward, alive = env.next(action)
        rewards_sum += reward

    return env.game.score, rewards_sum

def compare_with_random(env: GameInterface, agent1: ActorCritic, agent2: RandomAgent, num_eval_episodes: int = NUM_EVAL_EPISODES) -> list[float]:
    """Compare PPO agent with random agent"""
    scores1, rewards1 = [], []
    scores2, rewards2 = [], []

    for _ in range(num_eval_episodes):
        seed = eval_rng.randint(0, 2**31 - 1)

        score1, reward1 = evaluate_ActorCritic(env, agent1, seed)
        scores1.append(score1)
        rewards1.append(reward1)

        score2, reward2 = evaluate_RandomAgent(env, agent2, seed)
        scores2.append(score2)
        rewards2.append(reward2)

    print(
        f"[PPO Agent]\t:\tmean_score: {np.mean(scores1)},\tmean_reward: {np.mean(rewards1)}"
    )
    print(
        f"[Random Agent]\t:\tmean_score: {np.mean(scores2)},\tmean_reward: {np.mean(rewards2)}"
    )
    return scores1

def evaluate_ActorCritic_greedy(
    env: GameInterface,
    agent: ActorCritic,
    seed: int
) -> typing.Tuple[float, float]:
    """Evaluate PPO agent on one episode (greedy)"""
    env.reset(seed)
    init_rng = np.random.default_rng(seed)
    init_action = init_rng.integers(GameInterface.ACTION_NUM)
    feature, reward, alive = env.next(init_action)
    rewards_sum = reward

    while alive:
        with torch.no_grad():
            action = agent.get_act_eval(feature)

        feature, reward, alive = env.next(action)
        rewards_sum += reward

    return env.game.score, rewards_sum

def test_ppo(env: GameInterface, agent: ActorCritic, num_eval_episodes: int = NUM_EVAL_EPISODES) -> None:
    """Final testing after training (stochastic policy)"""
    agent.eval()
    scores = []
    for _ in range(num_eval_episodes):
        seed = final_rng.randint(0, 2**31 - 1)
        score, _ = evaluate_ActorCritic_greedy(env, agent, seed)
        scores.append(score)

    print("\n================ PPO TEST RESULTS ================")
    print(f" Mean Score: {np.mean(scores):.1f} ± {np.std(scores):.1f}")
    print(f" Max Score : {max(scores)}")
    print(f" Min Score : {min(scores)}")
    print("==================================================")

def train_online_ppo():
    """Main training loop for online PPO"""
    weight_dir = os.path.join(OUTPUT_DIR, "models")
    os.makedirs(weight_dir, exist_ok=True)
    
    print(f"\n[INFO] Run directory: {OUTPUT_DIR}")
    
    # Initialize environment
    REWARD_MODE = 2
    env = GameInterface(reward_mode=REWARD_MODE)
    state_dim = GameInterface.FEATURE_MAP_WIDTH * GameInterface.FEATURE_MAP_HEIGHT * 2
    action_dim = GameInterface.ACTION_NUM
    
    print(f"\n[INFO] Environment initialized")
    print(f"  State dim: {state_dim}, Action dim: {action_dim}")
    
    # Initialize model
    model = ActorCritic(state_dim, action_dim)
    random_agent = RandomAgent(action_dim)
    
    # Load BC pretrained weights
    if BC_MODEL_PATH is not None and isinstance(BC_MODEL_PATH, str) and os.path.exists(BC_MODEL_PATH):
        print(f"\n[INFO] Loading BC weights from {BC_MODEL_PATH}...")
        bc_sd = torch.load(BC_MODEL_PATH, weights_only=False)
        new_sd = {}
        for k, v in bc_sd.items():
            if k.startswith("net."):
                new_k = k.replace("net.", "actor.")
                new_sd[new_k] = v
        try:
            model.load_state_dict(new_sd, strict=False)
            print("[INFO] ✓ BC weights loaded into actor")
        except Exception as e:
            print(f"[WARN] Failed to load BC weights: {e}")
    else:
        print(f"[WARN] BC model not found, training from scratch")
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # Training history tracking
    episode_history = {
        'episode': [],
        'reward': [],
        'score': [],
        'steps': []
    }
    
    update_history = {
        'update': [],
        'actor_loss': [],
        'critic_loss': [],
        'entropy': [],
        'kl_div': [],
        'clip_frac': [],
        'total_loss': []
    }
    
    eval_history = {
        'episode': [],
        'eval_score': []
    }
    
    # Rollout buffer
    buffer = RolloutBuffer()
    
    # Training statistics
    total_steps = 0
    num_updates = 0
    best_eval_score = 0
    
    print(f"\n[INFO] Starting Online PPO Training")
    episode = 0
    
    while episode < NUM_EPISODES:
        # Reset environment
        state = env.reset()
        
        # First action (random initialization)
        init_action = np.random.randint(GameInterface.ACTION_NUM)
        state, _, alive = env.next(init_action)
        episode_reward = 0.0
        episode_steps = 0
        
        # Collect episode
        while alive and episode_steps < MAX_STEPS_PER_EPISODE:
            # Get action from policy
            action, log_prob, value, _ = model.get_action(state)
            
            # Take action in environment
            next_state, reward, alive = env.next(action)
            
            # Store in buffer
            buffer.add(state, action, reward, value, log_prob, alive)
            
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            state = next_state
            
            # PPO update when buffer is full
            if len(buffer) >= BATCH_SIZE:
                # Get last value for bootstrap
                if alive:
                    with torch.no_grad():
                        _, last_value = model(torch.FloatTensor(state).unsqueeze(0))
                        last_value = last_value.item()
                else:
                    last_value = 0.0
                
                # Compute returns and advantages
                buffer.compute_returns_and_advantages(last_value, gamma=GAMMA, lambda_=LAMBDA)
                buffer_data = buffer.get()
                
                # PPO update
                metrics = ppo_update(
                    model, optimizer, buffer_data,
                    PPO_EPOCHS, MINI_BATCH_SIZE,
                    CLIP_EPS, VALUE_COEF, ENTROPY_COEF, MAX_GRAD_NORM
                )
                
                num_updates += 1
                
                # Log update metrics
                update_history['update'].append(num_updates)
                for key in ['actor_loss', 'critic_loss', 'entropy', 'kl_div', 'clip_frac', 'total_loss']:
                    update_history[key].append(metrics[key])
                
                print(f"Update {num_updates:4d} | Episode {episode:4d} | Steps {total_steps:6d}")
                print(f"  Loss: {metrics['total_loss']:.4f} | Actor: {metrics['actor_loss']:.4f} | "
                      f"Critic: {metrics['critic_loss']:.4f} | Entropy: {metrics['entropy']:.4f}")
                print(f"  KL: {metrics['kl_div']:+.4f} | Clip: {metrics['clip_frac']:.3f} | ")
                
                buffer.clear()
        
        # Episode finished
        episode_score = env.game.score
        episode += 1
        
        # Log episode metrics
        episode_history['episode'].append(episode)
        episode_history['reward'].append(episode_reward)
        episode_history['score'].append(episode_score)
        episode_history['steps'].append(episode_steps)
        
        # Periodic evaluation
        if episode % EVALUATE_EVERY == 0:
            print(f"\n{'='*60}")
            print(f"Evaluation at Episode {episode}")
            print(f"{'='*60}")
            eval_score = compare_with_random(env, model, random_agent)
            eval_history['episode'].append(episode)
            eval_history['eval_score'].append(eval_score)
            if np.mean(eval_score) > best_eval_score:
                best_eval_score = np.mean(eval_score)
                best_model_path = os.path.join(weight_dir, f"best_model.pt")
                torch.save(model.state_dict(), best_model_path)
                print(f"[INFO] Model saved → {best_model_path}\n")
            print(f"{'='*60}\n")
        
        # Save model periodically
        if episode % SAVE_EVERY == 0:
            model_path = os.path.join(weight_dir, f"episode_{episode}.pt")
            torch.save(model.state_dict(), model_path)
            print(f"[INFO] Model saved → {model_path}\n")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    
    # Load and test best model
    print("\n===== FINAL TEST =====")
    best_model = ActorCritic(state_dim, action_dim)
    best_model_path = os.path.join(weight_dir, "best_model.pt")
    if os.path.exists(best_model_path):
        print(f"\n[INFO] Loading best model from {best_model_path}...")
        best_model.load_state_dict(torch.load(best_model_path, weights_only=False))
        print("[INFO] ✓ Best model loaded")
    else:
        print(f"[WARN] Best model not found at {best_model_path}")

    test_ppo(env, best_model)

    # Save final model
    final_model_path = os.path.join(weight_dir, "final.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"\n[INFO] Final model saved → {final_model_path}")
    
    # Save training history (separate files for clarity)
    pd.DataFrame(episode_history).to_csv(os.path.join(OUTPUT_DIR, 'training_history.csv'), index=False)
    pd.DataFrame(update_history).to_csv(os.path.join(OUTPUT_DIR, 'update_history.csv'), index=False)
    pd.DataFrame(eval_history).to_csv(os.path.join(OUTPUT_DIR, 'eval_history.csv'), index=False)
    print(f"[INFO] Training history saved to {OUTPUT_DIR}")
    
    return model

if __name__ == "__main__":
    train_online_ppo()