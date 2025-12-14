#!/usr/bin/env python3
"""
Test Real Physics MCS
"""

from GameInterface import GameInterface
from mcs.MCS_real_physics import RealPhysicsMCSAgent
import numpy as np
import time

def test_real_physics_mcs(seed=888, num_sims=50, max_steps=50):
    """Test Real Physics MCS"""

    print("="*70)
    print("Real Physics MCS Test")
    print("="*70)
    print(f"Configuration:")
    print(f"  Seed: {seed}")
    print(f"  Simulations: {num_sims}")
    print(f"  Max Steps: {max_steps}")
    print("="*70)

    # Create environment and agent
    env = GameInterface()
    agent = RealPhysicsMCSAgent(num_simulations=num_sims)

    # Reset game
    env.reset(seed=seed)

    # First step random
    action = np.random.randint(0, env.action_num)
    feature, _, alive = env.next(action)

    step = 0
    scores = [0]
    start_time = time.time()

    print(f"\nGame starting...\n")

    while alive and step < max_steps:
        step += 1

        # Print progress
        if step % 5 == 0:
            elapsed = time.time() - start_time
            print(f"  Step {step:2d}: Score={env.game.score:3d}, "
                  f"Fruits={len(env.game.fruits):2d}, "
                  f"Time={elapsed:.1f}s")

        # MCS decision (using real physics)
        step_start = time.time()
        action = agent.predict(env)[0]
        decision_time = time.time() - step_start

        # Execute action
        feature, reward, alive = env.next(action)
        scores.append(env.game.score)

    total_time = time.time() - start_time

    print(f"\n{'='*70}")
    print("Game Over!")
    print(f"{'='*70}")
    print(f"Statistics:")
    print(f"  Final Score: {env.game.score}")
    print(f"  Total Steps: {step}")
    print(f"  Avg Score/Step: {env.game.score/step:.2f}")
    print(f"  Total Time: {total_time:.1f}s")
    print(f"  Avg Time/Step: {total_time/step:.2f}s")
    print(f"{'='*70}")

    return env.game.score, step


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Real Physics MCS Test')
    parser.add_argument('--seed', type=int, default=888, help='Random seed')
    parser.add_argument('--sims', type=int, default=50, help='Number of simulations')
    parser.add_argument('--steps', type=int, default=50, help='Maximum steps')

    args = parser.parse_args()

    test_real_physics_mcs(
        seed=args.seed,
        num_sims=args.sims,
        max_steps=args.steps
    )

    print("\nComplete!")
