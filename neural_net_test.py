from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


class ScratchMLP:
    """Two-hidden-layer MLP trained with mini-batch gradient descent."""

    def __init__(self, input_dim, hidden1_dim, hidden2_dim, output_dim, lr=0.02, seed=42):
        rng = np.random.default_rng(seed)
        self.lr = lr

        # Xavier/Glorot initialization for tanh activations
        lim1 = np.sqrt(6.0 / (input_dim + hidden1_dim))
        self.W1 = rng.uniform(-lim1, lim1, (input_dim, hidden1_dim))
        self.b1 = np.zeros((1, hidden1_dim))

        lim2 = np.sqrt(6.0 / (hidden1_dim + hidden2_dim))
        self.W2 = rng.uniform(-lim2, lim2, (hidden1_dim, hidden2_dim))
        self.b2 = np.zeros((1, hidden2_dim))

        lim3 = np.sqrt(6.0 / (hidden2_dim + output_dim))
        self.W3 = rng.uniform(-lim3, lim3, (hidden2_dim, output_dim))
        self.b3 = np.zeros((1, output_dim))

    def forward(self, X):
        self.X = X
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = np.tanh(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = np.tanh(self.Z2)

        # Linear output layer for unconstrained continuous joint angles
        self.Y_hat = self.A2 @ self.W3 + self.b3
        return self.Y_hat

    @staticmethod
    def mse_loss(Y_pred, Y_true):
        return float(np.mean((Y_pred - Y_true) ** 2))

    def backward(self, Y_pred, Y_true):
        batch_size = Y_true.shape[0]

        dY_hat = (2.0 / batch_size) * (Y_pred - Y_true)

        dW3 = self.A2.T @ dY_hat
        db3 = np.sum(dY_hat, axis=0, keepdims=True)

        dA2 = dY_hat @ self.W3.T
        dZ2 = dA2 * (1.0 - self.A2 ** 2)
        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (1.0 - self.A1 ** 2)
        dW1 = self.X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1


here = Path(__file__).parent
steps = 300
t = np.linspace(0, 1, steps, endpoint=False)[:, None]
X = np.hstack([t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])

Y = np.load(here / "best_gait.npy")
if Y.shape != (steps, 24):
    raise ValueError(f"Expected gait shape {(steps, 24)}, got {Y.shape}")

# Train / validation split (80% train, 20% val)
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))
split = int(0.8 * len(X))
train_idx, val_idx = indices[:split], indices[split:]

X_train, Y_train = X[train_idx], Y[train_idx]
X_val, Y_val = X[val_idx], Y[val_idx]

baseline_val_mse = float(np.mean((Y_val - Y_train.mean(axis=0)) ** 2))
print(f"Mean-predictor baseline Val MSE: {baseline_val_mse:.6f}")

model = ScratchMLP(
    input_dim=X.shape[1],
    hidden1_dim=128,
    hidden2_dim=128,
    output_dim=24,
    lr=0.02,
    seed=42,
)

epochs = 2000
batch_size = 32
train_losses = []
val_losses = []

for epoch in range(1, epochs + 1):
    perm = rng.permutation(len(X_train))
    for i in range(0, len(X_train), batch_size):
        b_idx = perm[i:i + batch_size]
        y_pred = model.forward(X_train[b_idx])
        model.backward(y_pred, Y_train[b_idx])

    train_losses.append(model.mse_loss(model.forward(X_train), Y_train))
    val_losses.append(model.mse_loss(model.forward(X_val), Y_val))

    if epoch % 250 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:4d}/{epochs} | "
            f"Train MSE: {train_losses[-1]:.6f} | "
            f"Val MSE: {val_losses[-1]:.6f}"
        )

plt.figure(figsize=(8, 4.5))
plt.plot(train_losses, label="Train MSE")
plt.plot(val_losses, label="Validation MSE")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss (rad²)")
plt.title("Scratch MLP Training & Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(here / "loss_curve.png", dpi=150)
print(f"Saved loss plot to {here / 'loss_curve.png'}")


print(f"Overall Y variance: {np.var(Y):.6f}")
print(f"Train MSE vs train mean: {np.mean((Y_train - Y_train.mean(axis=0)) ** 2):.6f}")

# Quick sanity check: can ScratchMLP fit a smooth function cleanly?
Y_smooth = np.column_stack([
    np.sin(2 * np.pi * t + k * 0.25) for k in range(24)
])
probe = ScratchMLP(3, 128, 128, 24, lr=0.05, seed=42)
for _ in range(1500):
    perm = rng.permutation(len(X))
    for i in range(0, len(X), 32):
        b = perm[i:i + 32]
        probe.backward(probe.forward(X[b]), Y_smooth[b])

print(f"Smooth-target sanity-check MSE: {probe.mse_loss(probe.forward(X), Y_smooth):.6f}")

# =========================================================
# SAVE TRAINED MODEL WEIGHTS AND TRAINING HISTORY
# =========================================================

# Save trained parameters, loss history, and learning rate to a compressed NumPy archive.
np.savez(
    here / "scratch_mlp_model.npz",
    W1=model.W1,
    b1=model.b1,
    W2=model.W2,
    b2=model.b2,
    W3=model.W3,
    b3=model.b3,
    train_losses=np.asarray(train_losses, dtype=np.float64),
    val_losses=np.asarray(val_losses, dtype=np.float64),
    lr=np.asarray([model.lr], dtype=np.float64),
)
print(f"Saved model to {here / 'scratch_mlp_model.npz'}")


# =========================================================
# PLOT PREDICTED VS. TARGET JOINT ANGLES
# =========================================================

# Run a forward pass over the full gait sequence to inspect all 24 predicted joint angles.
Y_pred_full = model.forward(X)

# Choose sample joint indices to compare NN predictions against raw GA targets.
sample_joints = [0, 1, 2]
fig, axes = plt.subplots(len(sample_joints), 1, figsize=(8, 6), sharex=True)

for ax, j_idx in zip(axes, sample_joints):
    # Plot raw GA angles as a dashed line and NN predictions as a solid line.
    ax.plot(Y[:, j_idx], label="GA Target (rad)", linestyle="--", alpha=0.75)
    ax.plot(Y_pred_full[:, j_idx], label="NN Prediction (rad)", linewidth=1.8)
    ax.set_ylabel(f"Joint {j_idx} (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

# Label the shared x-axis and save the comparison figure for coursework deliverables.
axes[-1].set_xlabel("Gait Step")
fig.suptitle("Predicted vs. Target Joint Angles Across Gait")
plt.tight_layout()
plt.savefig(here / "joint_predictions.png", dpi=150)
print(f"Saved joint comparison plot to {here / 'joint_predictions.png'}")