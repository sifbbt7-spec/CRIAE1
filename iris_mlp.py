
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.neural_network import MLPClassifier

iris = load_iris()                                      # Load Iris dataset
X, y = iris.data, iris.target                           # X = features, y = flower classes
print("Dataset shape:", X.shape)                         # Display 150 samples and 4 features

colors = np.array(["red", "green", "blue"])              # Define 3 colors
plt.scatter(X[:, 3], X[:, 1], c=colors[y])               # Visualize petal width vs sepal width
plt.xlabel("Petal width (cm)"); plt.ylabel("Sepal width (cm)")
plt.title("Iris Dataset"); plt.show()                    # Display graph

model = MLPClassifier(hidden_layer_sizes=(10, 10, 10),   # 3 hidden layers with 10 neurons each
                      max_iter=1000, random_state=42)    # Maximum 1000 iterations
model.fit(X, y)                                          # Train neural network
print("Training result:", model)                         # Display trained model
print("Accuracy:", model.score(X, y))                    # Calculate accuracy on all data
