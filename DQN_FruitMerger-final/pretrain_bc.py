"""
Behavior Cloning (BC) pretraining using transitions from a replay buffer.
Trains a policy network and saves the pretrained model.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Model initialization configuration
# Option 1: BC MLP model
# REPLAY_BUFFER_PATH = "buffer/replay_buffer_final.pt"
# SAVE_MODEL_PATH = "model_path/BC/BC_pretrained_policy.pt"

# Option 2: BC CNN model
REPLAY_BUFFER_PATH = "buffer/replay_buffer_final_cnn.pt"
SAVE_MODEL_PATH = "model_path/BC/BC_pretrained_policy_cnn.pt"

BATCH_SIZE = 256  # Batch size for training
EPOCHS = 50       # Number of training epochs
LR = 1e-3         # Learning rate

class BCDataset(Dataset):
    """Dataset for Behavior Cloning using replay buffer transitions."""
    def __init__(self, buffer):
        self.states = []
        self.actions = []
        print("[INFO] Loading transitions for BC...")
        for (state, action, reward, next_state, alive) in buffer:
            # Ensure action is int
            if hasattr(action, "shape") and action.shape == (1,):
                action = action.item()
            elif hasattr(action, "item"):
                action = action.item()
            action = int(action)

            self.states.append(torch.tensor(state, dtype=torch.float32))
            self.actions.append(torch.tensor(action, dtype=torch.long))

        self.states = torch.stack(self.states)
        self.actions = torch.stack(self.actions)

        print(f"[INFO] Total BC samples: {len(self.states)}")
        print(f"[INFO] State dimension: {self.states[0].shape}, "
              f"Action dimension: {self.actions.max().item() + 1}")

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]

class PolicyNetwork(nn.Module):
    """Simple MLP policy network."""
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)

def main():
    # Load replay buffer
    print(f"[INFO] Loading replay buffer from {REPLAY_BUFFER_PATH} ...")
    buffer = torch.load(REPLAY_BUFFER_PATH, weights_only=False)
    print(f"[INFO] Loaded {len(buffer)} transitions")

    # Create dataset and dataloader
    dataset = BCDataset(buffer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    state_dim = dataset.states.shape[1]
    action_dim = dataset.actions.max().item() + 1

    print(f"[INFO] State dim: {state_dim}, Action dim: {action_dim}")

    # Initialize model, optimizer, and loss
    model = PolicyNetwork(state_dim, action_dim)
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    avg_loss_list = []

    print("[INFO] Starting BC pretraining...")
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_states, batch_actions in dataloader:
            logits = model(batch_states)
            loss = criterion(logits, batch_actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        avg_loss_list.append(avg_loss)
        print(f"Epoch {epoch+1}/{EPOCHS}  Loss: {avg_loss:.4f}")

    # Save pretrained model
    os.makedirs(os.path.dirname(SAVE_MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), SAVE_MODEL_PATH)
    print(f"[INFO] BC pretrained policy saved → {SAVE_MODEL_PATH}")

    # Save loss history
    LOSS_PATH = os.path.join(os.path.dirname(SAVE_MODEL_PATH), "loss.npy")
    np.save(LOSS_PATH, np.array(avg_loss_list))
    print(f"[INFO] Loss history saved → {LOSS_PATH}")


if __name__ == "__main__":
    main()