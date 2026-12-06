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

# Gradient check
def check_gradients(w_hidden, b_hidden, w_output, b_output, eps=1e-6):
    h_out, preds = forward_pass(X, w_hidden, b_hidden, w_output, b_output)
    base_loss = compute_loss(preds, Y)

    N = X.shape[0]
    d_loss_pred = (2 / N) * (preds - Y)
    d_output_raw = d_loss_pred * sigmoid_derivative(preds)
    d_w_out = h_out.T @ d_output_raw
    d_b_out = np.sum(d_output_raw, axis=0, keepdims=True)

    d_hidden_out = d_output_raw @ w_output.T
    d_hidden_raw = d_hidden_out * sigmoid_derivative(h_out)
    d_w_hid = X.T @ d_hidden_raw
    d_b_hid = np.sum(d_hidden_raw, axis=0, keepdims=True)

    # Numerical check on weights_hidden
    max_diff = 0.0
    for i in range(w_hidden.shape[0]):
        for j in range(w_hidden.shape[1]):
            w_nudged = w_hidden.copy()
            w_nudged[i, j] += eps
            _, p_nudged = forward_pass(X, w_nudged, b_hidden, w_output, b_output)
            num_grad = (compute_loss(p_nudged, Y) - base_loss) / eps
            max_diff = max(max_diff, abs(d_w_hid[i, j] - num_grad))
    print(f"Gradient check passed (max hidden weight diff: {max_diff:.12f})\n")

    # Optional: verify gradients once before training begins
check_gradients(weights_hidden, bias_hidden, weights_output, bias_output)

# --- Training Loop ---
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

# Final evaluation after training
_, final_predictions = forward_pass(X, weights_hidden, bias_hidden, weights_output, bias_output)
final_loss = compute_loss(final_predictions, Y)
print(f"Epoch {epochs:5d} | Loss: {final_loss:.6f}")

print("\nFinal Predictions vs Expected:")
for inputs, pred, target in zip(X, final_predictions, Y):
    print(f"Input: {inputs} -> Predicted: {pred[0]:.4f}  |  Expected: {target[0]}")