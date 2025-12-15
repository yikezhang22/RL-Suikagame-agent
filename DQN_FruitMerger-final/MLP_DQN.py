"""
MLP-based DQN for Suika Game (PaddlePaddle version)

This script implements a Deep Q-Network (DQN) agent with a multilayer
perceptron (MLP) for the fruit merging game, including experience replay,
target network updates, and evaluation against a random baseline.
"""
import os
import typing
import random
import collections
import numpy as np
import pandas as pd
import paddle
from paddle import nn
from paddle import optimizer
import torch
from GameInterface import GameInterface
from PRNG import PRNG

# Directories for saving outputs and replay buffer
OUTPUT_DIR = "model_path/MLP-DQN"
BUFFER_DIR = "buffer"

for d in [BUFFER_DIR, OUTPUT_DIR]:
    if not os.path.exists(d):
        os.mkdir(d)

# Hyperparameters
LEARN_FREQUENCY = 1          # Train every N steps
MEMORY_SIZE = 50000          # Replay buffer capacity
MEMORY_WARMUP_SIZE = 5000    # Steps before training starts
BATCH_SIZE = 32              # Training batch size
LEARNING_RATE = 0.001        # Optimizer learning rate
GAMMA = 0.99                 # Reward discount factor

EVALUATE_TIMES = 100         # Evaluation episodes

# Random seed generator for evaluation
evaluate_random = PRNG()
evaluate_random.seed("RedContritio")

class ReplayMemory(collections.deque):
    """
    Replay memory buffer to store experience tuples for training.
    """
    def __init__(self, max_size: int = MEMORY_SIZE) -> None:
        super().__init__(maxlen=max_size)

    def sample(
        self, batch_size: int
    ) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a minibatch of experiences from the buffer.
        Returns:
            Tuple of feature_batch, action_batch, reward_batch, next_feature_batch, alive_batch
        """
        minibatch = random.sample(self, batch_size)
        features, actions, rewards, next_features, alives = zip(*minibatch)
        feature_batch = np.stack(features)
        action_batch = np.array([a if np.isscalar(a) else a.item() for a in actions])
        reward_batch = np.array(rewards, dtype=np.float32)
        next_feature_batch = np.stack(next_features)
        alive_batch = np.array(alives, dtype=np.float32)

        return feature_batch, action_batch, reward_batch, next_feature_batch, alive_batch

def build_model(input_size: int, output_size: int) -> nn.Layer:
    """
    Build a multilayer perceptron model with 3 hidden layers.

    Args:
        input_size: Dimension of input features
        output_size: Number of output actions

    Returns:
        PaddlePaddle sequential model
    """
    model = nn.Sequential(
        nn.Linear(in_features=input_size, out_features=64),
        nn.ReLU(),
        nn.Linear(in_features=64, out_features=64),
        nn.ReLU(),
        nn.Linear(in_features=64, out_features=64),
        nn.ReLU(),
        nn.Linear(in_features=64, out_features=output_size),
    )

    return model

class RandomAgent:
    """
    Agent that selects actions randomly.
    """
    def __init__(self, action_num: int) -> None:
        self.action_num = action_num

    def sample(self, _feature: np.ndarray) -> np.ndarray:
        return self.predict(_feature)

    def predict(self, feature: np.ndarray) -> np.ndarray:
        return np.random.randint(0, self.action_num, size=(1))

class Agent:
    """
    Deep Q-Network agent with epsilon-greedy policy and target network.
    """
    def __init__(
        self,
        build_model: typing.Callable,
        feature_dim: int,
        action_num: int,
        e_greed: float = 0.1,
        e_greed_decrement: float = 1e-6,
        learning_rate: float = LEARNING_RATE,
        loss_func: typing.Callable[
            [paddle.Tensor, paddle.Tensor], paddle.Tensor
        ] = nn.MSELoss("mean"),
    ) -> None:
        self.policy_net = build_model(feature_dim, action_num)
        self.target_net = build_model(feature_dim, action_num)
        self.feature_dim = feature_dim
        self.action_num = action_num
        self.e_greed = e_greed
        self.e_greed_decrement = e_greed_decrement

        self.loss_func = loss_func
        self.optimizer = optimizer.Adam(
            parameters=self.policy_net.parameters(), learning_rate=learning_rate
        )

        self.global_step = 0
        self.update_target_steps = 200

    def sample(self, feature: np.ndarray) -> np.ndarray:
        """
        Select an action using epsilon-greedy strategy.

        Args:
            feature: Current state features

        Returns:
            Selected action as numpy array
        """
        if np.random.uniform() < self.e_greed:
            action = np.random.randint(0, self.action_num, size=(1))
        else:
            action = self.predict(feature)

        self.e_greed = max(0, self.e_greed - self.e_greed_decrement)

        return action

    def predict(self, feature: np.ndarray) -> np.ndarray:
        """
        Predict the best action from the policy network.

        Args:
            feature: Current state features

        Returns:
            Action with highest Q-value
        """
        with paddle.no_grad():
            action = self.policy_net(paddle.to_tensor(feature)).argmax()
        return action.numpy()

    def learn(
        self,
        feature: np.ndarray,
        action: int,
        reward: float,
        next_feature: np.ndarray,
        alive: bool,
    ):
        """
        Update the policy network by minimizing the loss between predicted Q-values and target Q-values.

        Args:
            feature: Current state features batch
            action: Actions taken batch
            reward: Rewards received batch
            next_feature: Next state features batch
            alive: Alive flags batch indicating if next state is terminal

        Returns:
            Loss value as float
        """
        if self.global_step % self.update_target_steps == 0:
            self.target_net.load_dict(self.policy_net.state_dict())
        self.global_step += 1

        feature_batch = paddle.to_tensor(feature, dtype="float32")
        action_batch = paddle.to_tensor(action, dtype="int32")
        reward_batch = paddle.to_tensor(reward, dtype="float32")
        next_feature_batch = paddle.to_tensor(next_feature, dtype="float32")
        alive_batch = paddle.to_tensor(alive, dtype="float32")

        output_policy = paddle.squeeze(self.policy_net(feature_batch))
        action_batch = paddle.squeeze(action_batch)
        action_batch_onehot = nn.functional.one_hot(action_batch, self.action_num)

        policy_q_value = paddle.sum(
            paddle.multiply(output_policy, action_batch_onehot), axis=1
        )

        with paddle.no_grad():
            output_target_next = paddle.squeeze(self.target_net(next_feature_batch))
            target_next_q_value = paddle.max(output_target_next, axis=1)

        target_q_value = paddle.squeeze(reward_batch) + GAMMA * paddle.squeeze(
            target_next_q_value
        ) * paddle.squeeze(alive_batch)

        loss = self.loss_func(policy_q_value, target_q_value)

        self.optimizer.clear_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

def run_episode(
    env: GameInterface, agent: Agent, memory: ReplayMemory, episode_id: int, debug=False
) -> float:
    """
    Run one episode of interaction between agent and environment.

    Args:
        env: Game environment interface
        agent: DQN agent
        memory: Replay memory buffer
        episode_id: Current episode number
        debug: Flag to print debug information

    Returns:
        Total accumulated reward for the episode
    """
    env.reset()

    step = 0
    total_rewards = 0
    action = np.random.randint(0, env.action_num)
    feature, _, alive = env.next(action)

    assert alive

    while alive:
        step += 1

        action = agent.sample(feature)
        next_feature, reward, alive = env.next(action)
        memory.append((feature, action, reward, next_feature, alive))

        if (
            len(memory) >= MEMORY_WARMUP_SIZE
            and agent.global_step % LEARN_FREQUENCY == 0
        ):
            (
                feature_batch,
                action_batch,
                reward_batch,
                next_feature_batch,
                alive_batch,
            ) = memory.sample(BATCH_SIZE)

            _loss = agent.learn(
                feature_batch,
                action_batch,
                reward_batch,
                next_feature_batch,
                alive_batch,
            )

        reward_sum = np.sum(reward)
        total_rewards += reward_sum
        feature = next_feature

        if debug and step % 20 == 0:
            print(
                f"Episode: {episode_id}, step: {step}, reward: {reward_sum}, e_greed: {agent.e_greed:.3f}"
            )
        if debug and step % 100 == 0:
            img_path = os.path.join(OUTPUT_DIR, f"episode_{episode_id}_step_{step}.png")
            env.game.draw()
            env.game.save_screen(img_path)

    return total_rewards

def evaluate(
    env: GameInterface, agent: Agent, seed: int = None
) -> typing.Tuple[float, float]:
    """
    Evaluate the agent's performance in the environment.

    Args:
        env: Game environment interface
        agent: Agent to evaluate
        seed: Optional random seed for environment reset

    Returns:
        Tuple of (final score, total accumulated reward)
    """
    env.reset(seed)
    action = np.random.randint(0, env.action_num)
    feature, _, alive = env.next(action)
    total_rewards = 0

    while alive:
        action = agent.predict(feature)
        feature, reward, alive = env.next(action)

        reward_sum = np.sum(reward)
        total_rewards += reward_sum

    return env.game.score, total_rewards

def compare_with_random(env: GameInterface, agent1: Agent, agent2: RandomAgent, num_eval_episodes: int = EVALUATE_TIMES) -> list[float]:
    """
    Compare the trained agent's performance with a random agent.

    Args:
        env: Game environment interface
        agent: Trained agent
        action_count: Number of possible actions
    """
    scores1, rewards1 = [], []
    scores2, rewards2 = [], []

    for _ in range(num_eval_episodes):
        seed = evaluate_random.random()

        score1, reward1 = evaluate(env, agent, seed)
        scores1.append(score1)
        rewards1.append(reward1)

        score2, reward2 = evaluate(env, random_agent, seed)
        scores2.append(score2)
        rewards2.append(reward2)

    print(
        f"[DQN Agent]\t:\tmean_score: {np.mean(scores1)},\tmean_reward: {np.mean(rewards1)}"
    )
    print(
        f"[Random Agent]\t:\tmean_score: {np.mean(scores2)},\tmean_reward: {np.mean(rewards2)}"
    )
    return scores1


if __name__ == "__main__":
    feature_map_height = GameInterface.FEATURE_MAP_HEIGHT
    feature_map_width = GameInterface.FEATURE_MAP_WIDTH
    REWARD_MODE = 2

    action_dim = GameInterface.ACTION_NUM
    feature_dim = feature_map_height * feature_map_width * 2
    initial_e_greed = 0.5
    e_greed_decrement = 1e-6

    env = GameInterface(reward_mode=REWARD_MODE)
    memory = ReplayMemory(MEMORY_SIZE)
    agent = Agent(build_model, feature_dim, action_dim, initial_e_greed, e_greed_decrement)
    random_agent = RandomAgent(action_dim)

    weight_dir = os.path.join(OUTPUT_DIR, "models")
    os.makedirs(weight_dir, exist_ok=True)

    history_path = os.path.join(OUTPUT_DIR, "training_history.csv")

    history = {
        "episode": [],
        "reward": [],
        "epsilon": [],
    }

    print("Warm up.")
    while len(memory) < MEMORY_WARMUP_SIZE:
        run_episode(env, agent, memory, -1)

    max_episode = 5000
    episode_per_save = max_episode // 20
    print("Start training.")
    for episode_id in range(max_episode + 1):
        total_reward = run_episode(env, agent, memory, episode_id)
        if episode_id % episode_per_save == 0:
            model_path = os.path.join(weight_dir, f"episode_{episode_id}.pdparams")
            paddle.save(agent.policy_net.state_dict(), model_path)
            print(f"Saved model to {model_path}")
            print(f"Episode {episode_id} | Epsilon={agent.e_greed:.3f} | Reward={total_reward:.2f}")
            score = compare_with_random(env, agent, random_agent)
            torch.save(list(memory), os.path.join(BUFFER_DIR, "replay_buffer.pt"))
            print(f"[INFO] Saved replay buffer with {len(memory)} transitions")

        history["episode"].append(episode_id)
        history["reward"].append(total_reward)
        history["epsilon"].append(agent.e_greed)
    
    FINAL_PARAM_PATH = os.path.join(weight_dir,"final.pdparams")

    paddle.save(agent.policy_net.state_dict(), FINAL_PARAM_PATH)
    print(f"Training complete, final model saved to {FINAL_PARAM_PATH}")

    pd.DataFrame(history).to_csv(history_path, index=False)
    print(f"Training history saved to {history_path}")

    torch.save(list(memory), os.path.join(BUFFER_DIR, "replay_buffer_final.pt"))
    print("[INFO] Final replay buffer saved.")