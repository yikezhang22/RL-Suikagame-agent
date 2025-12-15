"""
PPO Inference & Playback for Fruit Merger.

- Uses a trained ActorCritic model to play the game.
- Visualizes feature maps and highlights chosen actions.
- Records gameplay to a video file.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from torch.distributions import Categorical

from Game import visualize_feature
from GameInterface import GameInterface
from render_utils import cover

class ActorCritic(nn.Module):
    """Actor-Critic network for PPO."""
    def __init__(self, state_dim, action_dim):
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

    def forward(self, x):
        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)
        return logits, value

    def get_action(self, state):
        """Deterministic action selection for inference."""
        with torch.no_grad():
            x = torch.FloatTensor(state).unsqueeze(0)
            logits, _ = self.forward(x)
            dist = Categorical(logits=logits)
            return dist.probs.argmax(dim=-1).item()

class PPOPlayer:
    """Plays Fruit Merger using a trained PPO model and records video."""
    def __init__(self, model_path: str, video_path: str = "ppo_playback.mp4"):
        self.model_path = model_path
        self.video_path = video_path

        # Initialize environment
        self.env = GameInterface(reward_mode=2)
        H, W = GameInterface.FEATURE_MAP_HEIGHT, GameInterface.FEATURE_MAP_WIDTH
        self.state_dim = H * W * 2
        self.action_dim = GameInterface.ACTION_NUM

        # Load trained model
        self.agent = ActorCritic(self.state_dim, self.action_dim)
        state_dict = torch.load(self.model_path, map_location="cpu")
        self.agent.load_state_dict(state_dict)
        self.agent.eval()

        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_out = cv2.VideoWriter(
            self.video_path, fourcc, 30, (self.env.game.width, self.env.game.height)
        )

        # Windows
        self.WINNAME = "fruit-merger AI"
        self.WINNAME2 = "feature map"
        cv2.namedWindow(self.WINNAME)
        cv2.namedWindow(self.WINNAME2)

    def highlight_action(self, screen: np.ndarray, action: int) -> np.ndarray:
        """Draw semi-transparent red rectangle over chosen action."""
        unit_w = self.env.game.width / self.action_dim
        overlay = np.zeros_like(screen, dtype=np.uint8)
        cv2.rectangle(
            overlay,
            (int(action * unit_w), 0),
            (int((action + 1) * unit_w), self.env.game.height),
            (0, 0, 255, 60),
            -1,
        )
        cover(screen, overlay, 1)
        return screen

    def play(self, frames_per_action: int = 15, frame_delay_ms: int = 33):
        """Main inference loop."""
        feature, _, alive = self.env.next(np.random.randint(0, self.action_dim))
        total_reward = 0

        while alive:
            # 1. Feature visualization
            reshaped = feature.reshape((GameInterface.FEATURE_MAP_HEIGHT,
                                        GameInterface.FEATURE_MAP_WIDTH, 2))
            vis_img = visualize_feature(reshaped, self.env.game.resolution).astype(np.uint8)
            cv2.imshow(self.WINNAME2, vis_img)

            # 2. Select action
            action = self.agent.get_action(feature)

            # 3. Draw game + highlight
            screen = self.env.game.draw()
            self.highlight_action(screen, action)
            cv2.imshow(self.WINNAME, screen)

            # 4. Smooth animation & video recording
            for _ in range(frames_per_action):
                screen = self.env.game.draw()
                self.highlight_action(screen, action)
                cv2.imshow(self.WINNAME, screen)
                self.video_out.write(cv2.cvtColor(screen, cv2.COLOR_BGRA2BGR))
                key = cv2.waitKey(frame_delay_ms)
                if key in [ord("q"), 27]:
                    alive = False
                    break

            if not alive:
                break
            if cv2.getWindowProperty(self.WINNAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            # 5. Step environment
            feature, reward, alive = self.env.next(action)
            total_reward += np.sum(reward)

        print(f"\nFinal Score: {self.env.game.score}")
        print(f"Total Reward: {total_reward}\n")

        self.video_out.release()
        print(f"Video saved as {self.video_path}")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    model_path = "model_path/PPO/Default/models/final.pt"
    player = PPOPlayer(model_path)
    player.play()