from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Fix random seeds across Python/NumPy/PyTorch so comparisons are reproducible.
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Use GPU if available, otherwise fall back to CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
here = Path(__file__).parent


class PyTorchSpiderMLP(nn.Module):
    """Equivalent two-hidden-layer MLP in PyTorch for scratch-vs-library comparison."""

    def __init__(self, input_dim=3, hidden1_dim=128, hidden2_dim=128, output_dim=24):
        super().__init__()
        # Define layers sequentially: tanh hidden layers + linear output layer for joint angles.
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1_dim),
            nn.Tanh(),
            nn.Linear(hidden1_dim, hidden2_dim),
            nn.Tanh(),
            nn.Linear(hidden2_dim, output_dim),
        )

    def forward(self, x):
        # Pass input batch through the network to predict 24 joint angles.
        return self.net(x)


# Build the exact same phase inputs and load the evolved GA target gait.
steps = 300
t = np.linspace(0, 1, steps, endpoint=False)[:, None]
X = np.hstack([t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]).astype(np.float32)

Y = np.load(here / "best_gait.npy").astype(np.float32)
if Y.shape != (steps, 24):
    raise ValueError(f"Expected gait shape {(steps, 24)}, got {Y.shape}")

# Use the same 80/20 split convention as the from-scratch script.
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
train_idx, val_idx = indices[:split], indices[split:]

X_train = torch.from_numpy(X[train_idx]).to(device)
Y_train = torch.from_numpy(Y[train_idx]).to(device)
X_val = torch.from_numpy(X[val_idx]).to(device)
Y_val = torch.from_numpy(Y[val_idx]).to(device)

# Wrap training tensors in a DataLoader for shuffled mini-batches.
train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=32, shuffle=True)

model = PyTorchSpiderMLP(input_dim=3, hidden1_dim=128, hidden2_dim=128, output_dim=24).to(device)
criterion = nn.MSELoss()

# Adam adapts step sizes per parameter, which is a useful contrast to plain SGD in ScratchMLP.
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

epochs = 2000
pt_train_losses = []
pt_val_losses = []

for epoch in range(1, epochs + 1):
    # Switch model to training mode for gradient updates.
    model.train()
    for batch_x, batch_y in train_loader:
        # Clear gradients from the previous step before backpropagating.
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = criterion(preds, batch_y)
        # Autograd computes all gradients automatically via reverse-mode AD.
        loss.backward()
        optimizer.step()

    # Evaluate train and validation MSE without tracking gradients.
    model.eval()
    with torch.no_grad():
        train_mse = criterion(model(X_train), Y_train).item()
        val_mse = criterion(model(X_val), Y_val).item()

    pt_train_losses.append(train_mse)
    pt_val_losses.append(val_mse)

    if epoch % 250 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:4d}/{epochs} | "
            f"PyTorch Train MSE: {train_mse:.6f} | "
            f"PyTorch Val MSE: {val_mse:.6f}"
        )

# Save the trained PyTorch model weights and loss history.
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "train_losses": pt_train_losses,
        "val_losses": pt_val_losses,
    },
    here / "pytorch_mlp_model.pt",
)
print(f"Saved PyTorch model to {here / 'pytorch_mlp_model.pt'}")

# If ScratchMLP saved its loss history, plot a direct comparison curve.
scratch_path = here / "scratch_mlp_model.npz"
if scratch_path.exists():
    scratch_data = np.load(scratch_path)
    scratch_val = scratch_data["val_losses"]

    plt.figure(figsize=(8, 4.5))
    plt.plot(scratch_val, label="Scratch MLP (Val MSE)", linestyle="--")
    plt.plot(pt_val_losses, label="PyTorch MLP + Adam (Val MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE Loss (rad²)")
    plt.title("Validation Loss Comparison: Scratch SGD vs. PyTorch Adam")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(here / "scratch_vs_pytorch.png", dpi=150)
    print(f"Saved comparison plot to {here / 'scratch_vs_pytorch.png'}")