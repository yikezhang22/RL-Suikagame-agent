import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import deque
import typing
from GameInterface import GameInterface
from PRNG import PRNG

evaluate_random = PRNG()
evaluate_random.seed("RedContritio")

# ==================== CONFIGURATION ====================
BC_MODEL_PATH = "BC/BC_pretrained_policy_cnn.pt"
OUTPUT_DIR = "PPO DQN+CNN with BC"

# Training hyperparameters
NUM_EPISODES = 2000         # Total episodes to train
BATCH_SIZE = 2048           # Steps before PPO update
PPO_EPOCHS = 10             # PPO update epochs per batch
MINI_BATCH_SIZE = 256       # Mini-batch size for PPO updates
LR = 1e-4
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
ENTROPY_COEF = 0.01
VALUE_COEF = 0.5

MAX_GRAD_NORM = 0.5
# Dropout for actor & critic (used in eval/train mode switching)
DROPOUT = 0.2

# Evaluation
EVALUATE_EVERY = 100        # Evaluate every N episodes
EVALUATE_TIMES = 25         # Number of evaluation episodes
SAVE_EVERY = 100            # Save model every N episodes

# Game settings
MAX_STEPS_PER_EPISODE = 500  # Safety limit

class RandomAgent:
    def __init__(self, action_num: int):
        self.action_num = action_num

    def sample(self) -> np.ndarray:
        return self.predict()

    def predict(self):
        return np.random.randint(0, self.action_num)

# ==================== Actor-Critic Network ====================
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # Actor network with dropout layers
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

        # Critic network with dropout layers
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)
        return logits, value
    
    def get_action(self, state, eval_mode=False):
        """Sample action from policy. If eval_mode=True, temporarily set model to eval()."""
        was_training = self.training
        if eval_mode:
            self.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            logits, value = self.forward(state_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
        # restore training mode if changed
        if eval_mode and was_training:
            self.train()
        return action.item(), log_prob.item(), value.item(), entropy.item()


# ==================== Rollout Buffer ====================
class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        self.alives = []
        
    def add(self, state, action, reward, value, log_prob, done, alive):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
        self.alives.append(1.0 if alive else 0.0)
    
    def compute_returns_and_advantages(self, last_value, gamma, lambda_):
        """Compute GAE advantages and returns"""
        rewards = np.array(self.rewards)
        values = np.array(self.values + [last_value])
        dones = np.array(self.dones)
        
        advantages = np.zeros_like(rewards)
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
                next_done = 0  # Bootstrap from last state if not done
            else:
                next_value = values[t + 1]
                next_done = dones[t]
            
            delta = rewards[t] + gamma * next_value * (1 - next_done) - values[t]
            gae = delta + gamma * lambda_ * (1 - next_done) * gae
            advantages[t] = gae
        
        returns = advantages + values[:-1]
        return returns, advantages
    
    def get(self):
        """Get all data as tensors"""
        return {
            'states': torch.FloatTensor(np.array(self.states)),
            'actions': torch.LongTensor(self.actions),
            'old_log_probs': torch.FloatTensor(self.log_probs),
            'returns': None,  # Will be set after compute_returns_and_advantages
            'advantages': None  # Will be set after compute_returns_and_advantages
        }
    
    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()
        self.alives.clear()
    
    def __len__(self):
        return len(self.states)

# ==================== PPO Update Function ====================
def ppo_update(model, optimizer, buffer_data, ppo_epochs, mini_batch_size, clip_eps, value_coef, entropy_coef):
    """Perform PPO updates"""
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
    
    for epoch in range(ppo_epochs):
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
            optimizer.step()
            
            # Metrics
            with torch.no_grad():
                kl = (mb_old_log_probs - log_probs).mean()
                clip_frac = ((ratio < 1 - clip_eps) | (ratio > 1 + clip_eps)).float().mean()
            
            # length = ppo_epochs * len(buffer_data) / mini_batch_size
            update_metrics['actor_loss'].append(actor_loss.item())
            update_metrics['critic_loss'].append(critic_loss.item())
            update_metrics['entropy'].append(entropy.mean().item())
            update_metrics['kl_div'].append(kl.item())
            update_metrics['clip_frac'].append(clip_frac.item())
            update_metrics['total_loss'].append(loss.item())
    
    return {k: np.mean(v) for k, v in update_metrics.items()}

# # ==================== Evaluation Function ====================
def evaluate(
    env: GameInterface, agent: RandomAgent, seed: int = None
) -> typing.Tuple[float, float]:
    env.reset(seed)
    action = 0
    _, _, alive = env.next(action)
    rewards_sum = 0

    while alive:
        action = agent.predict()
        _, reward, alive = env.next(action)

        reward_sum = np.sum(reward)
        rewards_sum += reward_sum

    return env.game.score, rewards_sum

def evaluate_ActorCritic(
    env: GameInterface, agent: ActorCritic, seed: int = None
) -> typing.Tuple[float, float]:
    env.reset(seed)
    action = 0
    feature, _, alive = env.next(action)
    rewards_sum = 0

    while alive:
        action, _, _, _ = agent.get_action(feature)
        feature, reward, alive = env.next(action)

        reward_sum = np.sum(reward)
        rewards_sum += reward_sum

    return env.game.score, rewards_sum

def compare_with_random(env: GameInterface, agent: ActorCritic, action_count: int) -> None:
    random_agent = RandomAgent(action_count)

    scores1, rewards1 = [], []
    scores2, rewards2 = [], []

    for _ in range(EVALUATE_TIMES):
        seed = evaluate_random.random()

        score1, reward1 = evaluate_ActorCritic(env, agent, seed)
        scores1.append(score1)
        rewards1.append(reward1)

        score2, reward2 = evaluate(env, random_agent, seed)
        scores2.append(score2)
        rewards2.append(reward2)

    print(
        f"[PPO Agent]\t:\tmean_score: {np.mean(scores1)},\tmean_reward: {np.mean(rewards1)}"
    )
    print(
        f"[Random Agent]\t:\tmean_score: {np.mean(scores2)},\tmean_reward: {np.mean(rewards2)}"
    )
    return scores1

# ==================== Main Training Loop ====================
def train_online_ppo():
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(OUTPUT_DIR, timestamp)
    weight_dir = os.path.join(run_dir, "models")
    os.makedirs(weight_dir, exist_ok=True)
    
    print(f"\n[INFO] Run directory: {run_dir}")
    
    # Initialize environment
    REWARD_MODE = 2
    env = GameInterface(reward_mode=REWARD_MODE)
    state_dim = GameInterface.FEATURE_MAP_WIDTH * GameInterface.FEATURE_MAP_HEIGHT * 2
    action_dim = GameInterface.ACTION_NUM
    
    print(f"\n[INFO] Environment initialized")
    print(f"  State dim: {state_dim}, Action dim: {action_dim}")
    
    # Initialize model
    model = ActorCritic(state_dim, action_dim)
    
    # Load BC pretrained weights
    if os.path.exists(BC_MODEL_PATH):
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
    
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # FIXED: Separate tracking for episodes and updates
    episode_history = {
        'episode': [],
        'reward': [],
        'score': [],
        'steps': []
    }
    
    update_history = {
        'update': [],
        'episode_at_update': [],
        'steps_at_update': [],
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
    
    # Running statistics
    recent_rewards = deque(maxlen=100)
    recent_scores = deque(maxlen=100)
    total_steps = 0
    num_updates = 0
    
    print(f"\n[INFO] Starting Online PPO Training")
    print(f"[INFO] Hyperparameters:")
    print(f"  Episodes: {NUM_EPISODES}, Batch size: {BATCH_SIZE}")
    print(f"  LR: {LR}, CLIP_EPS: {CLIP_EPS}, ENTROPY_COEF: {ENTROPY_COEF}")
    print(f"  PPO epochs: {PPO_EPOCHS}, Mini-batch: {MINI_BATCH_SIZE}\n")
    
    episode = 0
    
    while episode < NUM_EPISODES:
        # Reset environment
        state = env.reset()
        
        # First action (random initialization)
        action = 0
        state, reward, alive = env.next(action)
        
        episode_reward = reward
        episode_steps = 1
        
        # Collect episode
        while alive and episode_steps < MAX_STEPS_PER_EPISODE:
            # Get action from policy
            action, log_prob, value, _ = model.get_action(state)
            
            # Take action in environment
            next_state, reward, alive = env.next(action)
            
            # Store in buffer
            done = not alive
            buffer.add(state, action, reward, value, log_prob, done, alive)
            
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
                returns, advantages = buffer.compute_returns_and_advantages(
                    last_value, GAMMA, LAMBDA
                )
                
                # Get buffer data
                buffer_data = buffer.get()
                buffer_data['returns'] = torch.FloatTensor(returns)
                buffer_data['advantages'] = torch.FloatTensor(advantages)
                
                # PPO update
                metrics = ppo_update(
                    model, optimizer, buffer_data,
                    PPO_EPOCHS, MINI_BATCH_SIZE,
                    CLIP_EPS, VALUE_COEF, ENTROPY_COEF
                )
                
                num_updates += 1
                
                # Log update metrics
                update_history['update'].append(num_updates)
                update_history['episode_at_update'].append(episode)
                update_history['steps_at_update'].append(total_steps)
                for key in ['actor_loss', 'critic_loss', 'entropy', 'kl_div', 'clip_frac', 'total_loss']:
                    update_history[key].append(metrics[key])
                
                print(f"Update {num_updates:4d} | Episode {episode:4d} | Steps {total_steps:6d}")
                print(f"  Loss: {metrics['total_loss']:.4f} | Actor: {metrics['actor_loss']:.4f} | "
                      f"Critic: {metrics['critic_loss']:.4f} | Entropy: {metrics['entropy']:.4f}")
                print(f"  KL: {metrics['kl_div']:+.4f} | Clip: {metrics['clip_frac']:.3f} | "
                      f"AvgReward(100): {np.mean(recent_rewards) if recent_rewards else 0:.1f}")
                
                buffer.clear()
            
            if not alive:
                break
        
        # Episode finished
        episode_score = env.game.score
        recent_rewards.append(episode_reward)
        recent_scores.append(episode_score)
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
            eval_score = compare_with_random(env, model, env.action_num)
            eval_history['episode'].append(episode)
            eval_history['eval_score'].append(eval_score)
            val_scores = validate_ppo(env, model)
            print(f"[VALIDATION] Mean score: {np.mean(val_scores):.1f}")
            print(f"{'='*60}\n")
        
        # Save model periodically
        if episode % SAVE_EVERY == 0:
            model_path = os.path.join(weight_dir, f"episode_{episode}.pt")
            torch.save(model.state_dict(), model_path)
            print(f"[INFO] Model saved → {model_path}\n")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    
    print("\n===== FINAL VALIDATION =====")
    val_scores = validate_ppo(env, model)
    print(f"Final validation score: {np.mean(val_scores):.1f}")

    print("\n===== TEST SET =====")
    test_scores = test_ppo(env, model)
    print(f"Final test set score: {np.mean(test_scores):.1f}")

    # Save final model
    final_model_path = os.path.join(weight_dir, "final_model.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"\n[INFO] Final model saved → {final_model_path}")
    
    # Save training history (separate files for clarity)
    pd.DataFrame(episode_history).to_csv(os.path.join(run_dir, 'episode_history.csv'), index=False)
    pd.DataFrame(update_history).to_csv(os.path.join(run_dir, 'update_history.csv'), index=False)
    pd.DataFrame(eval_history).to_csv(os.path.join(run_dir, 'eval_history.csv'), index=False)
    print(f"[INFO] Training history saved to {run_dir}")
    
    # Plot training curves
    plot_training_curves(episode_history, update_history, eval_history, run_dir)
    
    return model

def plot_training_curves(episode_history, update_history, eval_history, save_dir):
    """Plot and save training metrics"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    
    # Row 1: Episode metrics
    episodes = episode_history['episode']
    
    # Rewards
    axes[0, 0].plot(episodes, episode_history['reward'], alpha=0.3, label='Raw')
    if len(episode_history['reward']) > 10:
        window = 50
        smoothed = pd.Series(episode_history['reward']).rolling(window, min_periods=1).mean()
        axes[0, 0].plot(episodes, smoothed, linewidth=2, label=f'MA({window})', color='orange')
    axes[0, 0].set_title('Episode Rewards', fontweight='bold')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Scores
    axes[0, 1].plot(episodes, episode_history['score'], alpha=0.3, label='Raw')
    if len(episode_history['score']) > 10:
        window = 50
        smoothed = pd.Series(episode_history['score']).rolling(window, min_periods=1).mean()
        axes[0, 1].plot(episodes, smoothed, linewidth=2, label=f'MA({window})', color='orange')
    axes[0, 1].set_title('Episode Scores', fontweight='bold')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Steps
    axes[0, 2].plot(episodes, episode_history['steps'], alpha=0.3, label='Raw')
    if len(episode_history['steps']) > 10:
        window = 50
        smoothed = pd.Series(episode_history['steps']).rolling(window, min_periods=1).mean()
        axes[0, 2].plot(episodes, smoothed, linewidth=2, label=f'MA({window})', color='orange')
    axes[0, 2].set_title('Episode Lengths', fontweight='bold')
    axes[0, 2].set_xlabel('Episode')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Row 2: Training losses (by update)
    updates = update_history['update']
    
    axes[1, 0].plot(updates, update_history['total_loss'], linewidth=2)
    axes[1, 0].set_title('Total Loss', fontweight='bold')
    axes[1, 0].set_xlabel('Update')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(updates, update_history['actor_loss'], linewidth=2, label='Actor')
    axes[1, 1].plot(updates, update_history['critic_loss'], linewidth=2, label='Critic')
    axes[1, 1].set_title('Actor & Critic Loss', fontweight='bold')
    axes[1, 1].set_xlabel('Update')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    axes[1, 2].plot(updates, update_history['entropy'], linewidth=2)
    axes[1, 2].set_title('Entropy', fontweight='bold')
    axes[1, 2].set_xlabel('Update')
    axes[1, 2].grid(True, alpha=0.3)
    
    # Row 3: PPO metrics
    axes[2, 0].plot(updates, update_history['kl_div'], linewidth=2)
    axes[2, 0].axhline(y=0.02, color='r', linestyle='--', alpha=0.5, label='Target')
    axes[2, 0].axhline(y=-0.02, color='r', linestyle='--', alpha=0.5)
    axes[2, 0].set_title('KL Divergence', fontweight='bold')
    axes[2, 0].set_xlabel('Update')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)
    
    axes[2, 1].plot(updates, update_history['clip_frac'], linewidth=2)
    axes[2, 1].set_title('Clip Fraction', fontweight='bold')
    axes[2, 1].set_xlabel('Update')
    axes[2, 1].grid(True, alpha=0.3)
    
    # Evaluation scores
    if eval_history['episode']:
        axes[2, 2].plot(eval_history['episode'], eval_history['eval_score'], 'o-', 
                       linewidth=2, markersize=8, color='green')
        axes[2, 2].set_title('Evaluation Scores', fontweight='bold')
        axes[2, 2].set_xlabel('Episode')
        axes[2, 2].grid(True, alpha=0.3)
    else:
        axes[2, 2].text(0.5, 0.5, 'No evaluation data', ha='center', va='center',
                       transform=axes[2, 2].transAxes)
    
    plt.suptitle('Online PPO Training with DQN + CNN + Behavioral Cloning - Fruit Merger Game', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[INFO] Training curves saved → {save_path}")
    plt.show()

def validate_ppo(env, agent, num_games=100, start_seed=9000):
    agent.eval()
    scores = []

    for i in range(num_games):
        env.reset(seed=start_seed + i)
        action = 0
        state, _, alive = env.next(action)

        while alive:
            action, _, _, _ = agent.get_action(state)  # greedy（其实 PPO 是随机采样，但 eval() 下不影响）
            state, _, alive = env.next(action)

        scores.append(env.game.score)

    agent.train()
    return scores

def test_ppo(env, agent, num_episodes=100, start_seed=1000):
    agent.eval()
    scores = []

    for episode in range(num_episodes):
        env.reset(seed=start_seed + episode)
        action = 0
        state, _, alive = env.next(action)

        while alive:
            action, _, _, _ = agent.get_action(state)
            state, _, alive = env.next(action)

        scores.append(env.game.score)

    print("\n================ PPO TEST RESULTS ================")
    print(f" Mean Score: {np.mean(scores):.1f} ± {np.std(scores):.1f}")
    print(f" Max Score : {max(scores)}")
    print(f" Min Score : {min(scores)}")
    print("==================================================")

    agent.train()
    return scores

if __name__ == "__main__":
    train_online_ppo()