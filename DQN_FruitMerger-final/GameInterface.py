"""
GameInterface: High-level RL interface for the fruit merging game.
Handles action decoding, reward calculation, and feature extraction.
"""

import random
import typing
import cv2
import numpy as np
from Game import GameCore

class GameInterface:
    """RL interface for fruit merging game"""
    ACTION_NUM = 16
    SIMULATE_FPS = 60

    FEATURE_MAP_WIDTH, FEATURE_MAP_HEIGHT = 16, 20

    def __init__(self, reward_mode: int = 2) -> None:
        """
        Args:
            reward_mode (int): Reward calculation mode
                - Mode 1: Comprehensive (merge + space + height + combo penalties)
                - Mode 2: Simple (score delta only)
                - Mode 3: Balanced (merge + space + height + combo, no invalid penalty)
        """
        self.game = GameCore()
        self.action_num = GameInterface.ACTION_NUM
        self.action_segment_len = self.game.width / GameInterface.ACTION_NUM
        # State tracking for reward calculation
        self.consecutive_merges = 0  # Track consecutive merge count for combo bonus
        self.prev_fruit_count = 0    # Track fruit count for density calculation

        # Reward configuration
        self.reward_mode = reward_mode

    def reset(self, seed: int = None) -> None:
        """Reset game to initial state"""
        self.game.reset(seed)
        self.consecutive_merges = 0
        self.prev_fruit_count = 0

    def simulate_until_stable(self) -> None:
        """Run physics until all fruits stabilize (low velocity, no collisions)"""
        self.game.update_until_stable(GameInterface.SIMULATE_FPS)

    def decode_action(self, action: int) -> typing.Tuple[int, int]:
        """Convert action index [0, 15] to x-coordinate"""
        x = int((action + 0.5) * self.action_segment_len)
        return (x, 0)

    def calculate_space_utilization(self) -> float:
        """Return proportion of game area occupied by fruits [0, 1]"""
        if len(self.game.fruits) == 0:
            return 0.0

        total_area = self.game.width * self.game.height
        occupied_area = sum([np.pi * f.r ** 2 for f in self.game.fruits])

        return min(occupied_area / total_area, 1.0)

    def calculate_max_height_ratio(self) -> float:
        """Return how close highest fruit is to game-over line [0, 1]"""
        if len(self.game.fruits) == 0:
            return 0.0
        min_y = min([f.y - f.r for f in self.game.fruits])
        height_ratio = 1.0 - (min_y / self.game.height)

        return max(0.0, min(height_ratio, 1.0))

    def calculate_comprehensive_reward(self,
                                      score_delta: int,
                                      current_fruit: int,
                                      alive: bool,
                                      prev_score: int) -> float:
        """
        Comprehensive reward with 5 components:
        1. Merge: 2^fruit_type (exponential)
        2. Space penalty: -utilization × 10
        3. Height penalty: -height_ratio × 5
        4. Combo bonus: (combo-1) × 3
        5. Invalid action: -current_fruit × 3
        """
        reward = 0.0
        if score_delta > 0:
            if score_delta >= 100:
                merge_reward = 2 ** 11
            else:
                merge_reward = 2 ** score_delta
            reward += merge_reward

            self.consecutive_merges += 1
        else:
            self.consecutive_merges = 0

            invalid_penalty = -current_fruit * 3
            reward += invalid_penalty

        space_utilization = self.calculate_space_utilization()
        space_penalty = -space_utilization * 10
        reward += space_penalty

        height_ratio = self.calculate_max_height_ratio()
        height_penalty = -height_ratio * 5
        reward += height_penalty

        if self.consecutive_merges > 1:
            combo_bonus = (self.consecutive_merges - 1) * 3
            reward += combo_bonus

        return reward
    
    def calculate_reward_mode2(self,
                               score_delta: int,
                               current_fruit: int,
                               alive: bool,
                               prev_score: int) -> float:
        """Simple reward: score delta only, sparse but unbiased"""
        reward = 0.0
        reward += float(score_delta)

        return reward

    def calculate_reward_mode3(self,
                               score_delta: int,
                               current_fruit: int,
                               alive: bool,
                               prev_score: int) -> float:
        """Balanced reward: merge + space + height + combo (no invalid penalty)"""
        reward = 0.0
        if score_delta > 0:
            if score_delta >= 100:
                merge_reward = 2 ** 11
            else:
                merge_reward = 2 ** score_delta
            reward += merge_reward

            self.consecutive_merges += 1
        else:
            self.consecutive_merges = 0

            invalid_penalty = -current_fruit * 3
            reward += invalid_penalty

        space_utilization = self.calculate_space_utilization()
        space_penalty = -space_utilization * 10
        reward += space_penalty

        height_ratio = self.calculate_max_height_ratio()
        height_penalty = -height_ratio * 5
        reward += height_penalty

        if self.consecutive_merges > 1:
            combo_bonus = (self.consecutive_merges - 1) * 3
            reward += combo_bonus
        
        return reward

    def next(self, action: int) -> typing.Tuple[np.ndarray, int, bool]:
        """
        Execute one step: drop fruit, simulate, return (obs, reward, done).
        
        Returns:
            observation: Flattened 2-channel feature map (640,)
            reward: Calculated based on reward_mode
            done: True if game over
        """
        current_fruit = self.game.current_fruit_type

        score_1 = self.game.score

        self.game.click(self.decode_action(action))
        self.simulate_until_stable()

        feature = self.game.get_features(
            GameInterface.FEATURE_MAP_WIDTH, GameInterface.FEATURE_MAP_HEIGHT
        )

        score_2 = self.game.score
        score_delta = score_2 - score_1
        alive = self.game.alive

        # Select reward function
        if self.reward_mode == 1:
            reward = self.calculate_comprehensive_reward(
                score_delta, current_fruit, alive, score_1
            )
        elif self.reward_mode == 3:
            reward = self.calculate_reward_mode3(
                score_delta, current_fruit, alive, score_1
            )
        else:
            reward = self.calculate_reward_mode2(
                score_delta, current_fruit, alive, score_1
            )

        flatten_feature = feature.flatten().astype(np.float32)

        return flatten_feature, reward, alive

    def auto_play(self):
        """Run game with random actions for debugging. Press 'q' or ESC to quit"""
        WINNAME, VIDEO_FPS = "fruit-merger", 5
        cv2.namedWindow(WINNAME)

        while True:
            action = random.randint(0, self.action_num - 1)
            feature, reward, alive = self.next(action)

            self.game.draw()
            cv2.imshow(WINNAME, self.game.__screen)

            key = cv2.waitKey(int(1000 / VIDEO_FPS))

            print(feature.shape)

            if not alive:
                self.game.rclick((0, 0))

            if key == ord("q") or key == 27:
                break
            # close the window
            if cv2.getWindowProperty(WINNAME, cv2.WND_PROP_VISIBLE) <= 0:
                break

        cv2.destroyAllWindows()

if __name__ == "__main__":
    gi = GameInterface()
    gi.auto_play()