import numpy as np

# Four XOR input pairs: shape (4, 2)
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Expected XOR outputs: shape (4, 1)
Y = np.array([
    [0],
    [1],
    [1],
    [0]
])

print("Inputs (X):")
print(X)
print("Shape:", X.shape)

print("\nExpected Outputs (Y):")
print(Y)
print("Shape:", Y.shape)

# 1. Random weights and biases
rng = np.random.default_rng(42)
weights_hidden = rng.standard_normal((2, 4))
bias_hidden = rng.standard_normal((1, 4))

weights_output = rng.standard_normal((4, 1))
bias_output = rng.standard_normal((1, 1))

# 2. Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 3. Forward pass through both layers
hidden_raw = (X @ weights_hidden) + bias_hidden
hidden_out = sigmoid(hidden_raw)

output_raw = (hidden_out @ weights_output) + bias_output
predictions = sigmoid(output_raw)

print("Predicted vs Expected:")
for pred, target in zip(predictions, Y):
    print(f"Predicted: {pred[0]:.4f}  |  Expected: {target[0]}")

# Loss function (Mean Squared Error)
def compute_loss(predictions, targets):
    return np.mean((predictions - targets) ** 2)

# Test with all guesses = 0.5 (expected result: 0.25)
test_preds = np.full((4, 1), 0.5)
print(f"Test loss (all 0.5s): {compute_loss(test_preds, Y):.4f}")

# Current untrained network loss
loss = compute_loss(predictions, Y)
print(f"Initial network loss: {loss:.4f}")