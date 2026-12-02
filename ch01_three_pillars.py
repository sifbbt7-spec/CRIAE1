import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. DATASET
rng = np.random.default_rng(0)                     # Initialize random generator
N = 50                                             # Number of samples
x = rng.uniform(0, 10, N)                          # Generate input values
y = 3*x + 5 + rng.normal(0, 2, N)                 # Generate targets: y = 3x + 5 + noise

# 2. MATHEMATICS: COST AND NORMAL EQUATION
def cost(w, b): return np.mean((w*x + b - y)**2)  # Calculate Mean Squared Error

X = np.c_[x, np.ones(N)]                           # Add Bias column
w_exact, b_exact = np.linalg.solve(X.T @ X, X.T @ y) # Calculate exact least-squares solution

# 3. ALGORITHMICS: GRADIENT DESCENT
w, b, lr, epochs = 0., 0., 0.01, 5000             # Initialize parameters and learning settings
history = []                                       # Store cost values

for _ in range(epochs):                            # Repeat training
    error = w*x + b - y                            # Calculate prediction errors
    w -= lr * 2*np.mean(error*x)                   # Update weight using its gradient
    b -= lr * 2*np.mean(error)                     # Update Bias using its gradient
    history.append(cost(w, b))                     # Save current cost

# 4. PROGRAMMING: SCIKIT-LEARN
lib = LinearRegression().fit(x.reshape(-1, 1), y)  # Train Scikit-learn model

print(f"Normal equation  : w={w_exact:.3f}, b={b_exact:.3f}")
print(f"Gradient descent : w={w:.3f}, b={b:.3f}")
print(f"Scikit-learn     : w={lib.coef_[0]:.3f}, b={lib.intercept_:.3f}")
print(f"Final cost (MSE) : {history[-1]:.3f}")

# 5. GRAPHS
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8)) # Create two graphs
xs = np.linspace(0, 10, 100)                          # Generate points for regression lines

ax1.scatter(x, y, s=15, alpha=0.6, label="Data")       # Display original data
ax1.plot(xs, w*xs+b, "r", label="Gradient Descent")    # Plot Gradient Descent
ax1.plot(xs, w_exact*xs+b_exact, "k--", label="Normal Equation") # Plot exact solution
ax1.set(xlabel="x", ylabel="y"); ax1.legend()          # Set labels and legend

ax2.plot(history)                                     # Plot cost history
ax2.set(xlabel="Iteration", ylabel="Cost J(w,b)", yscale="log") # Configure axes
ax2.grid(alpha=0.3)                                   # Display grid

# 6. SAVE RESULTS
fig.tight_layout()                                    # Adjust graph layout
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures") # Output folder
os.makedirs(out, exist_ok=True)                       # Create folder if necessary
fig.savefig(os.path.join(out, "ch01_three_pillars.png"), dpi=200, bbox_inches="tight") # Save image
plt.show()                                            # Display graphs
