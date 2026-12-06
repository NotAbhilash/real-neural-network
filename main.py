import numpy as np

# XOR Data
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

Y = np.array([
    [0],
    [1],
    [1],
    [0]
])

#Helper functions
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(s):
    return s * (1 - s)

def compute_loss(predictions, targets):
    return np.mean((predictions - targets) ** 2)

def forward_pass(inputs, w_hidden, b_hidden, w_output, b_output):
    h_raw = (inputs @ w_hidden) + b_hidden
    h_out = sigmoid(h_raw)
    out_raw = (h_out @ w_output) + b_output
    preds = sigmoid(out_raw)
    return h_out, preds

# Initializers
rng = np.random.default_rng(42)
weights_hidden = rng.standard_normal((2, 4))
bias_hidden = rng.standard_normal((1, 4))
weights_output = rng.standard_normal((4, 1))
bias_output = rng.standard_normal((1, 1))

# --- Predictions BEFORE training ---
_, initial_predictions = forward_pass(X, weights_hidden, bias_hidden, weights_output, bias_output)
print("Before training:")
for inputs, pred, target in zip(X, initial_predictions, Y):
    rounded = int(round(pred[0]))
    print(f"Input: {inputs} -> Raw: {pred[0]:.4f} | Rounded: {rounded} | Expected: {target[0]}")

# --- Training Loop ---
print("\nTraining:")
learning_rate = 0.1
epochs = 10000
N = X.shape[0]

for epoch in range(epochs):
    # 1. Forward pass
    hidden_out, predictions = forward_pass(X, weights_hidden, bias_hidden, weights_output, bias_output)

    # 2. Loss
    loss = compute_loss(predictions, Y)

    # 3. Backward pass
    d_loss_pred = (2 / N) * (predictions - Y)
    d_output_raw = d_loss_pred * sigmoid_derivative(predictions)
    d_weights_output = hidden_out.T @ d_output_raw
    d_bias_output = np.sum(d_output_raw, axis=0, keepdims=True)

    d_hidden_out = d_output_raw @ weights_output.T
    d_hidden_raw = d_hidden_out * sigmoid_derivative(hidden_out)
    d_weights_hidden = X.T @ d_hidden_raw
    d_bias_hidden = np.sum(d_hidden_raw, axis=0, keepdims=True)

    # 4. Update all four parameters
    weights_output -= learning_rate * d_weights_output
    bias_output -= learning_rate * d_bias_output
    weights_hidden -= learning_rate * d_weights_hidden
    bias_hidden -= learning_rate * d_bias_hidden

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss: {loss:.6f}")

# --- Predictions AFTER training (with rounded answers) ---
_, final_predictions = forward_pass(X, weights_hidden, bias_hidden, weights_output, bias_output)
final_loss = compute_loss(final_predictions, Y)
print(f"Epoch {epochs:5d} | Loss: {final_loss:.6f}")

print("\nAfter Training:")
for inputs, pred, target in zip(X, final_predictions, Y):
    rounded = int(round(pred[0]))
    print(f"Input: {inputs} -> Raw: {pred[0]:.4f} | Rounded: {rounded} |  Expected: {target[0]}")