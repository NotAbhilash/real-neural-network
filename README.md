# XOR Neural Network

A simple neural network built from scratch in Python using NumPy to learn the XOR logic gate. No machine learning libraries like PyTorch or TensorFlow are used—just matrix multiplication, sigmoid activations, and manual backpropagation.

## Setup and Usage

1. **Clone the repository and enter the project folder:**
   ```bash
   git https://github.com/NotAbhilash/real-neural-network.git
   cd real-neural-network
   ```

2. **Create and activate a virtual environment (macOS/Linux):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install the required package:**
   ```bash
   python3 -m pip install -r requirements.txt
   ```

4. **Run the program:**
   ```bash
   python3 main.py
   ```

## What You Should See When It Works

When `main.py` runs, it prints the network's progress across three stages:

* **Before training:** The initial random weights predict `1` for all four XOR inputs (`[0, 0]`, `[0, 1]`, `[1, 0]`, `[1, 1]`), getting half of the truth table wrong.
* **During training:** Every `1,000` epochs, the script prints the Mean Squared Error (MSE) loss, which drops steadily from roughly `0.261` down to `0.001` over `10,000` epochs.
* **After training:** The raw predictions move close to `0` and `1` (around `0.03`–`0.04` for `0` targets and `0.96` for `1` targets), and all four rounded outputs match the expected XOR answers (`0, 1, 1, 0`).