"""
Real Physics MCS - Monte Carlo Search using real physics simulation

Key Features:
1. Uses GameInterface's real pymunk physics engine
2. Real ball bouncing, collision, and merging
3. Intelligent reward system:
   - Merge reward
   - Position advantage reward (small fruit on big fruit)
   - Future 3-step reward accumulation
"""

import numpy as np
import math
import copy
from typing import List, Dict, Optional
from Game import FRUIT_RADIUS

class RealPhysicsConfig:
    """Real Physics MCS Configuration"""

    # MCS parameters
    C_PUCT = 1.5                    # Exploration-exploitation balance
    NUM_SIMULATIONS = 256           # Number of simulations per step

    # Rollout parameters
    ROLLOUT_STEPS = 2              # Steps per rollout (increased to 5 for longer lookahead)
    FUTURE_STEPS = 5                # Steps for future reward calculation

    # Reward weights
    MERGE_REWARD = 100.0            # Base merge reward (significantly increased to encourage merging)
    POSITION_REWARD = 10.0          # Position advantage reward (increased to encourage merge opportunities)
    HEIGHT_PENALTY = 2.0            # Height penalty (reduced to prioritize merging)
    DEATH_PENALTY = 20000.0           # Game over penalty

    # Physics simulation parameters
    PHYSICS_STEPS_PER_ACTION = 160   # Physics steps per action (pymunk steps)
    WAIT_FRAMES = 10                # Frames to wait for stability

class RealPhysicsNode:
    """MCS Node"""
    __slots__ = ['parent', 'action', 'prior', 'visit_count', 'total_value',
                 'children', 'game_state_snapshot']

    def __init__(self, parent=None, action: int = None, prior: float = 1.0):
        self.parent = parent
        self.action = action
        self.prior = prior
        self.visit_count = 0
        self.total_value = 0.0
        self.children: Dict[int, 'RealPhysicsNode'] = {}
        self.game_state_snapshot = None  # Save game state snapshot

    def get_value(self) -> float:
        """Get Q value"""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def get_puct(self) -> float:
        """Calculate PUCT value"""
        if self.parent is None:
            return 0.0

        q = self.get_value()
        u = (RealPhysicsConfig.C_PUCT * self.prior *
             math.sqrt(self.parent.visit_count) / (1 + self.visit_count))
        return q + u

    def select_child(self):
        """Select best child node - simplified strategy: prioritize unvisited, then select highest Q value"""
        # If there are unvisited nodes, randomly select one
        unvisited = [child for child in self.children.values() if child.visit_count == 0]
        if unvisited:
            return np.random.choice(unvisited)

        # All visited, select highest Q value
        return max(self.children.values(), key=lambda c: c.get_value())

    def expand(self, valid_actions: List[int]):
        """Expand node"""
        for action in valid_actions:
            if action not in self.children:
                prior = 1.0 / len(valid_actions)
                self.children[action] = RealPhysicsNode(
                    parent=self, action=action, prior=prior
                )

    def update(self, value: float):
        """Backpropagation update"""
        self.visit_count += 1
        self.total_value += value

    def best_action(self) -> int:
        """Select action with most visits"""
        if not self.children:
            return 8  # Default to middle position
        return max(self.children.items(), key=lambda x: x[1].visit_count)[0]

class RealPhysicsMCS:
    """MCS using real physics"""

    def __init__(self):
        self.root: Optional[RealPhysicsNode] = None
        self.config = RealPhysicsConfig()

    def search(self, env, num_simulations: int) -> int:
        """
        Two-step lookahead search:
        1. Drop a ball at each position
        2. After physics update, drop another ball at each position
        3. Accumulate rewards from both steps, select highest

        Args:
            env: GameInterface environment (real physics)
            num_simulations: Ignored (not needed)

        Returns:
            Best action
        """
        # Save current environment state
        original_state = self._save_state(env)

        # Check topmost fruit at each x position
        current_type = env.game.current_fruit_type
        action_segment_len = env.game.width / 16

        # Record topmost (smallest y) fruit at each action position
        top_fruits_by_action = {}  # {action: (y, type)}

        for ball, fruit in zip(env.game.balls, env.game.fruits):
            x = ball.body.position.x
            y = ball.body.position.y
            action_pos = int(x / action_segment_len)
            action_pos = max(0, min(15, action_pos))

            # Update topmost fruit at this position
            if action_pos not in top_fruits_by_action or y < top_fruits_by_action[action_pos][0]:
                top_fruits_by_action[action_pos] = (y, fruit.type)

        # Find positions where top fruit matches current type
        top_match_actions = []
        for action_pos, (y, ftype) in top_fruits_by_action.items():
            if ftype == current_type:
                top_match_actions.append(action_pos)

        # Filter dangerous actions (don't drop in columns that will cause immediate death)
        safe_actions = []
        danger_actions = []  # Record which positions are unsafe

        for a in range(16):
            # If no fruit in this column, definitely safe
            if a not in top_fruits_by_action:
                safe_actions.append(a)
                continue

            top_y, _ = top_fruits_by_action[a]

            # If topmost fruit exceeds death line (init_y), it's dangerous
            if top_y <= env.game.init_y:
                danger_actions.append(a)
            else:
                safe_actions.append(a)

        # If all positions are dangerous (extreme case), still allow all actions to avoid deadlock
        if len(safe_actions) == 0:
            actions_to_try = list(range(16))
        else:
            actions_to_try = safe_actions

        # Mark positions that can merge (for bonus)
        merge_actions = set()
        if top_match_actions:
            merge_actions.update(top_match_actions)
        else:
            # Find all mergeable positions (including adjacent)
            for ball, fruit in zip(env.game.balls, env.game.fruits):
                if fruit.type == current_type:
                    fruit_x = ball.body.position.x
                    action_pos = int(fruit_x / action_segment_len)
                    action_pos = max(0, min(15, action_pos))
                    for offset in [-1, 0, 1]:
                        action_idx = action_pos + offset
                        if 0 <= action_idx < 16:
                            merge_actions.add(action_idx)

        # Don't allow merging at dangerous positions
        merge_actions = {m for m in merge_actions if m not in danger_actions}

        # Record total reward for each first step action
        action_rewards = {}

        # Iterate through actions to consider
        for action1 in actions_to_try:
            # Restore to initial state
            self._restore_state(env, original_state)

            # Record initial state
            score_before = env.game.score
            fruits_before = self._get_fruits_info(env)

            # Execute first step
            self._apply_action(env, action1)

            # Check if first step causes game over
            if not env.game.alive:
                # Game over, big penalty
                action_rewards[action1] = -RealPhysicsConfig.DEATH_PENALTY
                continue

            # Calculate first step reward
            reward1 = self._calculate_reward(env, score_before, fruits_before)

            # Record state after first step
            state_after_step1 = self._save_state(env)
            score_after1 = env.game.score
            fruits_after1 = self._get_fruits_info(env)

            # Calculate rewards for all second steps, find maximum
            max_reward2 = float('-inf')

            for action2 in range(16):
                # Restore to state after first step
                self._restore_state(env, state_after_step1)

                # Execute second step
                self._apply_action(env, action2)

                # Check if second step causes game over
                if not env.game.alive:
                    # Game over, big penalty
                    reward2 = -RealPhysicsConfig.DEATH_PENALTY
                else:
                    # Calculate second step reward
                    reward2 = self._calculate_reward(env, score_after1, fruits_after1)

                # Update maximum
                if reward2 > max_reward2:
                    max_reward2 = reward2

            # Total reward = first step reward + second step max reward
            action_rewards[action1] = reward1 + max_reward2

        # Restore state
        self._restore_state(env, original_state)

        # Select action with highest reward
        # If mergeable positions exist, must select from those; otherwise select from all positions
        safe_actions_set = set(actions_to_try)

        # Filter merge_actions, keep only safe ones
        merge_actions = merge_actions & safe_actions_set

        if len(merge_actions) > 0:
            # Available merge actions → force select from merge
            merge_rewards = {a: action_rewards[a] for a in merge_actions}
            best_action = max(merge_rewards.items(), key=lambda x: x[1])[0]

        else:
            # No merge actions → select from all safe actions
            if len(safe_actions_set) > 0:
                safe_rewards = {a: action_rewards[a] for a in safe_actions_set}
                best_action = max(safe_rewards.items(), key=lambda x: x[1])[0]
            else:
                # Extreme case: all actions are dangerous (rarely happens)
                # → Fall back to highest reward from all 16 actions
                best_action = max(action_rewards.items(), key=lambda x: x[1])[0]

        return best_action

    def _simulate(self, env):
        """Single simulation"""
        node = self.root
        path = [node]

        # 1. Selection - Select to leaf node
        while node.children and not self._is_terminal(env):
            node = node.select_child()
            path.append(node)

            # Execute action in environment
            if node.action is not None:
                self._apply_action(env, node.action)

        # 2. Expansion - If not terminal state, expand a new node
        if not self._is_terminal(env):
            # Check if there are unexpanded actions
            valid_actions = self._get_valid_actions(env)
            unexpanded = [a for a in valid_actions if a not in node.children]

            if unexpanded:
                # Use intelligent policy to select action to expand (prioritize merge)
                action = self._rollout_policy(env)
                # If intelligently selected action already expanded, randomly choose an unexpanded one
                if action not in unexpanded:
                    action = np.random.choice(unexpanded)

                # Only expand this one action
                node.expand([action])
                node = node.children[action]
                path.append(node)
                self._apply_action(env, action)

        # 3. Simulation (Rollout) - Use real physics simulation
        value = self._rollout(env)

        # 4. Backpropagation
        for n in path:
            n.update(value)

    def _rollout(self, env) -> float:
        """
        Rollout using real physics engine

        Each step:
        1. Execute action (real physics)
        2. Calculate immediate reward
        3. Accumulate future 3-step rewards
        """
        total_reward = 0.0
        rollout_steps = RealPhysicsConfig.ROLLOUT_STEPS

        for step in range(rollout_steps):
            if self._is_terminal(env):
                total_reward -= RealPhysicsConfig.DEATH_PENALTY
                break

            # Select action (simple policy: prefer middle)

            action = self._rollout_policy(env)

            # Record state before execution
            score_before = env.game.score
            fruits_before = self._get_fruits_info(env)

            # Execute action (real physics)
            self._apply_action(env, action)

            # Calculate reward
            reward = self._calculate_reward(env, score_before, fruits_before)

            # Future reward decay
            discount = 0.7 ** step
            total_reward += reward * discount

        return total_reward

    def _calculate_reward(self, env, score_before: float,
                         fruits_before: List[dict]) -> float:
        """
        Calculate intelligent reward

        Reward sources:
        1. Merge reward (score increase)
        2. Position advantage reward (small fruit on big fruit)
        3. Height penalty
        """
        reward = 0.0

        # 1. Merge reward (score change)
        score_delta = env.game.score - score_before
        if score_delta > 0:
            # Merge occurred!
            reward += score_delta * RealPhysicsConfig.MERGE_REWARD

        # 2. Position advantage reward
        position_bonus = self._evaluate_positions(env, fruits_before)
        reward += position_bonus

        # 3. Height penalty
        height_penalty = self._calculate_height_penalty(env)
        reward -= height_penalty

        return reward

    def _evaluate_positions(self, env, fruits_before: List[dict]) -> float:
        """
        Evaluate position advantage

        Rules:
        - Small fruit on top of next level fruit: +0.5 reward
        - Same fruit adjacent: +1.0 reward
        """
        bonus = 0.0
        fruits_now = self._get_fruits_info(env)

        # Check each fruit
        for fruit in fruits_now:
            fruit_type = fruit['type']
            fruit_y = fruit['y']

            # Check if there's a next level fruit below
            for other in fruits_now:
                if other['type'] == fruit_type + 1:  # Next level
                    # Check if it's above
                    if fruit_y < other['y'] and abs(fruit['x'] - other['x']) < 30:
                        bonus += RealPhysicsConfig.POSITION_REWARD * 0.5

                # Check if there's an adjacent fruit of same type
                if other['type'] == fruit_type and fruit != other:
                    distance = math.sqrt(
                        (fruit['x'] - other['x'])**2 +
                        (fruit['y'] - other['y'])**2
                    )
                    if distance < 60:  # Adjacent
                        bonus += RealPhysicsConfig.POSITION_REWARD * 1.0

        return bonus

    def _calculate_height_penalty(self, env) -> float:
        """Calculate height penalty"""
        balls = env.game.balls
        if not balls:
            return 0.0

        # Find highest point
        min_y = min(b.body.position.y for b in balls)

        # Game height
        game_height = env.game.height
        warning_line_y = env.game.init_y  # Red line position (0.15 * height)

        # Calculate occupancy ratio
        height_ratio = (min_y-warning_line_y ) / warning_line_y

        # Exponential penalty
        penalty = abs(RealPhysicsConfig.HEIGHT_PENALTY /(height_ratio+0.01))*(-1)
        return penalty

    def _get_fruits_info(self, env) -> List[dict]:
        """Get all fruit information"""
        fruits_info = []
        for ball, fruit in zip(env.game.balls, env.game.fruits):
            fruits_info.append({
                'type': fruit.type,
                'x': ball.body.position.x,
                'y': ball.body.position.y,
            })
        return fruits_info

    def _rollout_policy(self, env) -> int:
        """
        Intelligent Rollout policy: prioritize merge only, no other preference
        """
        # Get current fruit type to drop
        current_type = env.game.current_fruit_type

        # Get all fruit info on field
        fruits_info = self._get_fruits_info(env)

        # Initialize weights (all positions equal)
        weights = np.ones(16)

        # If there are fruits of same type on field, significantly increase weight for those positions
        action_segment_len = env.game.width / 16
        for fruit in fruits_info:
            if fruit['type'] == current_type:
                # Find action position corresponding to this fruit
                fruit_x = fruit['x']
                best_action = int(fruit_x / action_segment_len)
                best_action = max(0, min(15, best_action))  # Limit range

                # Significantly increase weight for this position and adjacent positions (encourage merge)
                for offset in [-1, 0, 1]:
                    action_idx = best_action + offset
                    if 0 <= action_idx < 16:
                        weights[action_idx] *= 100.0  # Increase weight 100x!

        # Normalize
        weights = weights / weights.sum()

        action = np.random.choice(16, p=weights)

        return action

    def _apply_action(self, env, action: int):
        """Execute action in environment (real physics)"""
        # Execute action
        env.next(action)
        if not env.game.alive:
            return
        # Wait for physics to stabilize
        for _ in range(RealPhysicsConfig.WAIT_FRAMES):
            env.game.space.step(1/60.0)

    def _get_valid_actions(self, env) -> List[int]:
        """Get valid actions"""
        # All 16 columns available (real physics handles collisions)
        return list(range(16))

    def _is_terminal(self, env) -> bool:
        """Check if terminal"""
        return not env.game.alive

    def _save_state(self, env) -> dict:
        """Save game state"""
        game = env.game
        state = {
            'score': game.score,
            'alive': game.alive,
            'current_fruit_type': game.current_fruit_type,
            'largest_fruit_type': game.largest_fruit_type,
            'balls': []
        }

        # Save all fruit information
        for ball, fruit in zip(game.balls, game.fruits):
            ball_info = {
                'type': fruit.type,
                'x': ball.body.position.x,
                'y': ball.body.position.y,
                'vx': ball.body.velocity.x,
                'vy': ball.body.velocity.y,
                'angle': ball.body.angle,
                'angular_velocity': ball.body.angular_velocity,
            }
            state['balls'].append(ball_info)

        return state

    def _restore_state(self, env, state: dict):
        """Restore game state"""
        game = env.game

        # Clear all fruits
        for ball in list(game.balls):
            game.space.remove(ball, ball.body)
        game.balls.clear()
        game.fruits.clear()

        # Restore basic state
        game.score = state['score']
        game.alive = state['alive']
        game.current_fruit_type = state['current_fruit_type']
        game.largest_fruit_type = state['largest_fruit_type']

        # Restore fruits
        from Game import Fruit
        for ball_info in state['balls']:
            # Create ball
            ball = game.create_ball(
                game.space,
                ball_info['x'],
                ball_info['y'],
                radius=FRUIT_RADIUS[ball_info['type']],
                type=ball_info['type']
            )
            ball.body.velocity = (ball_info['vx'], ball_info['vy'])
            ball.body.angle = ball_info['angle']
            ball.body.angular_velocity = ball_info['angular_velocity']

            # Create corresponding fruit
            fruit = Fruit(ball_info['type'], ball_info['x'], ball_info['y'])

            game.balls.append(ball)
            game.fruits.append(fruit)

class RealPhysicsMCSAgent:
    """Real Physics MCS Agent"""

    def __init__(self, num_simulations: int = 100):
        self.mcs = RealPhysicsMCS()
        self.num_simulations = num_simulations

    def predict(self, env) -> np.ndarray:
        """Predict action"""
        action = self.mcs.search(env, self.num_simulations)
        return np.array([action])

    def sample(self, env) -> np.ndarray:
        """Sample action"""
        return self.predict(env)

if __name__ == "__main__":
    print("="*70)
    print("Real Physics MCS")
    print("="*70)
    print("\nConfiguration:")
    print(f"  Simulations: {RealPhysicsConfig.NUM_SIMULATIONS}")
    print(f"  Rollout Steps: {RealPhysicsConfig.ROLLOUT_STEPS}")
    print(f"  Future Steps: {RealPhysicsConfig.FUTURE_STEPS}")
    print(f"\nRewards:")
    print(f"  Merge Reward: {RealPhysicsConfig.MERGE_REWARD}")
    print(f"  Position Reward: {RealPhysicsConfig.POSITION_REWARD}")
    print(f"  Height Penalty: {RealPhysicsConfig.HEIGHT_PENALTY}")
    print(f"  Death Penalty: {RealPhysicsConfig.DEATH_PENALTY}")
    print("="*70)