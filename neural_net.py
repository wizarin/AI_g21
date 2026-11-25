import numpy as np
from pathlib import Path
import ast   ##temp

class ScratchMLP:
    """A one-hidden-layer MLP trained with mini-batch gradient descent."""

    def __init__(self, input_dim, hidden_dim, output_dim, lr=0.01, seed=42):
        # A local seeded generator makes the initial weights reproducible.
        rng = np.random.default_rng(seed)
        self.lr = lr

        # Xavier/Glorot initialization keeps activations and gradients at
        # reasonable scales as values pass through each layer.
        limit1 = np.sqrt(6.0 / (input_dim + hidden_dim))
        self.W1 = rng.uniform(-limit1, limit1, (input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))

        limit2 = np.sqrt(6.0 / (hidden_dim + output_dim))
        self.W2 = rng.uniform(-limit2, limit2, (hidden_dim, output_dim))
        self.b2 = np.zeros((1, output_dim))

    def forward(self, X):
        # Map inputs to hidden activations, then produce continuous outputs.
        self.X = X
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = np.tanh(self.Z1)
        self.Y_hat = self.A1 @ self.W2 + self.b2  # linear output for joint angles
        return self.Y_hat

    @staticmethod
    def mse_loss(Y_pred, Y_true):
        # Mean squared error over all samples and output values.
        return np.mean((Y_pred - Y_true) ** 2)

    def backward(self, Y_pred, Y_true):
        # Compute parameter gradients for this batch, then update the weights.
        batch_size = Y_true.shape[0]

        # Derivative of MSE with respect to the predictions.
        dY_hat = (2.0 / batch_size) * (Y_pred - Y_true)

        # Gradients for the output layer's weights and biases.
        dW2 = self.A1.T @ dY_hat
        db2 = np.sum(dY_hat, axis=0, keepdims=True)

        # Backprop through tanh: d/dz tanh(z) = 1 - tanh(z)^2
        dA1 = dY_hat @ self.W2.T
        dZ1 = dA1 * (1.0 - self.A1 ** 2)

        dW1 = self.X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Take a gradient-descent step in the direction that reduces loss.
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1


# Example training data: phase features mapped to 24 joint-angle outputs.
steps = 300
t = np.linspace(0, 1, steps, endpoint=False)[:, None]
X = np.hstack([t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])  # shape: (300, 3)

# Replace this placeholder with a saved GA gait array of shape (300, 24).
# #Y = np.load(Path(__file__).with_name("best_gait.npy"))    #Y = np.zeros((steps, 24), dtype=np.float64)

Y = np.asarray(
    ast.literal_eval(Path(__file__).with_name("best_gait.txt").read_text()),
    dtype=np.float64,
)

if Y.shape != (steps, 24):
    raise ValueError(f"Expected gait shape {(steps, 24)}, got {Y.shape}")

model = ScratchMLP(input_dim=X.shape[1], hidden_dim=128, output_dim=24, lr=0.02)
losses = []

# Shuffle each epoch and train on batches; record full-dataset loss afterward.
for epoch in range(500):
    perm = np.random.permutation(len(X))
    for i in range(0, len(X), 32):
        idx = perm[i:i + 32]
        y_pred = model.forward(X[idx])
        model.backward(y_pred, Y[idx])

    full_pred = model.forward(X)
    losses.append(model.mse_loss(full_pred, Y))

print(f"Final MSE loss: {losses[-1]:.6f}")