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