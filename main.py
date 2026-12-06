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

# Sigmoid derivative (slope), taking sigmoid output 's'
def sigmoid_derivative(s):
    return s * (1 - s)

# Test 1: Middle of the curve (0.5 * (1 - 0.5) = 0.25)
print(f"Slope at 0.5: {sigmoid_derivative(0.5):.4f}")

# Test 2: Near the flat top of the curve (0.9 * (1 - 0.9) = 0.09)
print(f"Slope at 0.9: {sigmoid_derivative(0.9):.4f}")

# Optional boundary check: Completely flat ends (0.0 -> 0.0, 1.0 -> 0.0)
print(f"Slope at 1.0: {sigmoid_derivative(1.0):.4f}")

# --- Sub-step 3: Output layer adjustments ---
N = Y.shape[0]
d_loss_pred = (2/N)*(predictions - Y)
d_output_raw = d_loss_pred * sigmoid_derivative(predictions)

d_weights_output = hidden_out.T @ d_output_raw
d_bias_output = np.sum(d_output_raw , axis = 0 , keepdims=True)

print("d_weights_output shape:", d_weights_output.shape)
print("d_bias_output shape:", d_bias_output.shape)

# --- Tiny-nudge gradient check ---
epsilon = 1e-6

# 1. Nudge first weight in weights_output [0, 0]
w_out_nudged = weights_output.copy()
w_out_nudged[0, 0] += epsilon
pred_w_nudged = sigmoid((hidden_out @ w_out_nudged) + bias_output)
nudge_grad_w = (compute_loss(pred_w_nudged, Y) - loss) / epsilon

print(f"weights_output[0,0] -> Formula: {d_weights_output[0, 0]:.8f} | Nudge: {nudge_grad_w:.8f}")

# 2. Nudge bias_output [0, 0]
b_out_nudged = bias_output.copy()
b_out_nudged[0, 0] += epsilon
pred_b_nudged = sigmoid((hidden_out @ weights_output) + b_out_nudged)
nudge_grad_b = (compute_loss(pred_b_nudged, Y) - loss) / epsilon

print(f"bias_output[0,0]    -> Formula: {d_bias_output[0, 0]:.8f} | Nudge: {nudge_grad_b:.8f}")

# --- Sub-step 4: Hidden layer adjustments ---
d_hidden_out = d_output_raw @ weights_output.T
d_hidden_raw = d_hidden_out * sigmoid_derivative(hidden_out)

d_weights_hidden = X.T @ d_hidden_raw
d_bias_hidden = np.sum(d_hidden_raw, axis=0, keepdims=True)

print("d_weights_hidden shape:", d_weights_hidden.shape)
print("d_bias_hidden shape:", d_bias_hidden.shape)

# Tiny-nudge numerical check across EVERY weight and bias in the hidden layer
eps = 1e-6

# 1. Check all 8 weights in weights_hidden (2x4)
max_diff_w = 0.0
for i in range(weights_hidden.shape[0]):
    for j in range(weights_hidden.shape[1]):
        w_nudged = weights_hidden.copy()
        w_nudged[i, j] += eps

        h_out = sigmoid((X @ w_nudged) + bias_hidden)
        preds = sigmoid((h_out @ weights_output) + bias_output)
        nudged_loss = compute_loss(preds, Y)

        num_grad = (nudged_loss - loss) / eps
        diff = abs(d_weights_hidden[i, j] - num_grad)
        if diff > max_diff_w:
            max_diff_w = diff

# 2. Check all 4 biases in bias_hidden (1x4)
max_diff_b = 0.0
for j in range(bias_hidden.shape[1]):
    b_nudged = bias_hidden.copy()
    b_nudged[0, j] += eps

    h_out = sigmoid((X @ weights_hidden) + b_nudged)
    preds = sigmoid((h_out @ weights_output) + bias_output)
    nudged_loss = compute_loss(preds, Y)

    num_grad = (nudged_loss - loss) / eps
    diff = abs(d_bias_hidden[0, j] - num_grad)
    if diff > max_diff_b:
        max_diff_b = diff

print(f"Max difference (weights_hidden): {max_diff_w:.12f}")
print(f"Max difference (bias_hidden):    {max_diff_b:.12f}")

# --- Sub-step 5: Apply one gradient descent update ---
def forward_pass(inputs, w_hidden, b_hidden, w_output, b_output):
    h_raw = (inputs @ w_hidden) + b_hidden
    h_out = sigmoid(h_raw)
    out_raw = (h_out @ w_output) + b_output
    preds = sigmoid(out_raw)
    return h_out, preds

learning_rate = 0.1

# Step downhill (subtract learning_rate * gradient) for all 4 parameters
weights_output -= learning_rate * d_weights_output
bias_output -= learning_rate * d_bias_output
weights_hidden -= learning_rate * d_weights_hidden
bias_hidden -= learning_rate * d_bias_hidden

# Re-run forward pass with updated parameters
_, updated_predictions = forward_pass(X, weights_hidden, bias_hidden, weights_output, bias_output)
updated_loss = compute_loss(updated_predictions, Y)

print(f"\nLoss BEFORE update: {loss:.6f}")
print(f"Loss AFTER update:  {updated_loss:.6f}")

print("\nUpdated Predictions vs Expected:")
for pred, target in zip(updated_predictions, Y):
    print(f"Predicted: {pred[0]:.4f}  |  Expected: {target[0]}")