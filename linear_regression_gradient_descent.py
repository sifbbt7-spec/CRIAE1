import sys
import importlib
import numpy as np
from sklearn.datasets import make_regression
import matplotlib.pyplot as plt

print(f"Python {sys.version.split()[0]}")
print("-" * 40)

libs = ["numpy", "pandas", "sklearn", "matplotlib", "seaborn", "torch"]
for name in libs:
    try:
        mod = importlib.import_module(name)
        print(f"[OK]      {name:<11} {getattr(mod, 'version', '?')}")
    except ImportError:
        pkg = "scikit-learn" if name == "sklearn" else name
        print(f"[MISSING] {name:<11} -> python -m pip install {pkg}")

# PyTorch: test tensors and check for a GPU
try:
    import torch
    x = torch.tensor([1.0, 2.0, 3.0])
    print("-" * 40)
    print("Tensor test:", (x * 2).tolist())
    print("GPU available:", torch.cuda.is_available())
except ImportError:
    pass
np.random.seed(4)
n = 1
m = 100
x, y = make_regression(n_samples=m, n_features=n, noise=10)
y = y.reshape(y.shape[0], 1)
#ajouter le Bias a X
X = np.hstack((np.ones(x.shape), x))
#definir la fonction modele
def model(X, theta):
    return X.dot(theta) #shape: (m, 1)
#definir la fonction cout
def cost_function(X, y, theta):
    m = len(y)
    J = 1/(2*m) * np.sum((model(X, theta) - y)**2)
    return J
#definir la fonction gradient
def gradient(X, y, theta):
    return 1/m * X.T.dot((X.dot(theta) - y))
#algorithme de Gradient Descent
def gradient_descent(X, y, theta, learning_rate=0.001, iterations=1000):
    m = len(y)
    cost_history = np.zeros(iterations)
    print(cost_history.shape)
    theta_history = np.zeros((iterations, 2))
    for i in range(0, iterations):
        prediction = model(X, theta)
        theta = theta - learning_rate * gradient(X, y, theta)
        cost_history[i] = cost_function(X, y, theta)
        theta_history[i,:] = theta.T
    return theta, cost_history, theta_history
# utilisation de l'algorithme
np.random.seed(0)
theta = np.random.randn(2, 1)

iterations = 10
learning_rate = 0.3
theta, cost_history, theta_history = gradient_descent(X, y, theta, learning_rate=learning_rate, iterations = iterations)

a=plt.figure()
_=plt.plot(range(iterations),cost_history)

b=plt.figure()
_=plt.plot(x, y, 'b.')
for i in range(iterations):
  _=plt.plot(x, model(X, theta_history[i]), lw=1)