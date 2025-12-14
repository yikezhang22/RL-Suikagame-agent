#!/usr/bin/env python3
"""
Evaluate Real Physics MCS
Uses the same random seed system as evaluate.py for fair comparison
"""

import os
import sys
import numpy as np
from GameInterface import GameInterface
from PRNG import PRNG
from mcs.MCS_real_physics import RealPhysicsMCSAgent

# Use the same random seed as original evaluate.py
evaluate_random = PRNG()
evaluate_random.seed("RedContritio")


def evaluate_mcs(env, agent, seed, max_steps=200):
    """
    Evaluate MCS agent

    Args:
        env: GameInterface environment
        agent: MCS Agent
        seed: Random seed
        max_steps: Maximum steps

    Returns:
        (score, total_reward): Final score and total reward
    """
    env.reset(seed)

    # First step random
    action = np.random.randint(0, env.action_num)
    feature, reward, alive = env.next(action)

    total_reward = reward
    step = 0

    while alive and step < max_steps:
        step += 1

        # MCS decision
        action = agent.predict(env)[0]

        # Execute action
        feature, reward, alive = env.next(action)
        total_reward += reward

    return env.game.score, total_reward


if __name__ == "__main__":
    EVALUATE_TIMES = 100
    NUM_SIMULATIONS = 200  # MCS simulations per step
    MAX_STEPS = 200       # Max steps per episode

    print("="*70)
    print("Real Physics MCS Evaluation")
    print("="*70)
    print(f"Configuration:")
    print(f"  Evaluate Times: {EVALUATE_TIMES}")
    print(f"  MCS Simulations: {NUM_SIMULATIONS}")
    print(f"  Max Steps per Episode: {MAX_STEPS}")
    print("="*70)

    # Create environment and agent
    env = GameInterface()
    mcs_agent = RealPhysicsMCSAgent(num_simulations=NUM_SIMULATIONS)

    scores = []
    rewards = []

    print(f"\nStarting evaluation...\n")

    for i in range(EVALUATE_TIMES):
        # Use same seed as evaluate.py
        seed = evaluate_random.random()

        # Evaluate MCS
        score, reward = evaluate_mcs(env, mcs_agent, seed, max_steps=MAX_STEPS)
        scores.append(score)
        rewards.append(reward)
        print(f"  Episode {i+1:3d}/{EVALUATE_TIMES} | Score: {score:4d} | Reward: {reward:6.2f}")

        # Print progress
        if (i + 1) % 10 == 0:
            avg_score = np.mean(scores[-10:])
            print(f"  Progress: {i+1:3d}/{EVALUATE_TIMES} | "
                  f"Last 10 avg score: {avg_score:6.1f} | "
                  f"Current: {score:4d}")

    # Statistics
    print(f"\n{'='*70}")
    print("Evaluation Results")
    print(f"{'='*70}")
    print(f"[Real Physics MCS]:")
    print(f"  Mean Score:  {np.mean(scores):.2f}")
    print(f"  Mean Reward: {np.mean(rewards):.2f}")
    print(f"  Max Score:   {np.max(scores)}")
    print(f"  Max Reward:  {np.max(rewards):.2f}")
    print(f"  Min Score:   {np.min(scores)}")
    print(f"  Min Reward:  {np.min(rewards):.2f}")
    print(f"  Std Score:   {np.std(scores):.2f}")
    print(f"{'='*70}")

    # Save results
    results_file = "/Users/ycy/Downloads/mcts_standalone/mcs_real_physics_evaluation.txt"
    with open(results_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("Real Physics MCS Evaluation Results\n")
        f.write("="*70 + "\n")
        f.write(f"Evaluate Times: {EVALUATE_TIMES}\n")
        f.write(f"MCS Simulations: {NUM_SIMULATIONS}\n")
        f.write(f"Max Steps per Episode: {MAX_STEPS}\n")
        f.write("\n")
        f.write(f"Mean Score:  {np.mean(scores):.2f}\n")
        f.write(f"Mean Reward: {np.mean(rewards):.2f}\n")
        f.write(f"Max Score:   {np.max(scores)}\n")
        f.write(f"Max Reward:  {np.max(rewards):.2f}\n")
        f.write(f"Min Score:   {np.min(scores)}\n")
        f.write(f"Min Reward:  {np.min(rewards):.2f}\n")
        f.write(f"Std Score:   {np.std(scores):.2f}\n")
        f.write("="*70 + "\n")

        # Save all scores
        f.write("\nAll Scores:\n")
        f.write(str(scores) + "\n")

    print(f"\nResults saved to: {results_file}")
    print(f"\nEvaluation Complete!")
