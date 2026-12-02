
# Import required libraries
from pathlib import Path                                      # Manage folders and file paths
import numpy as np                                            # Numerical calculations
import matplotlib.pyplot as plt                               # Display and save images and graphs
from sklearn.datasets import load_digits                       # Load handwritten digit dataset
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay  # Evaluation metrics
from sklearn.model_selection import train_test_split           # Split dataset into training and testing
from sklearn.neural_network import MLPClassifier                # Artificial neural network
from sklearn.pipeline import make_pipeline                      # Combine preprocessing and model
from sklearn.preprocessing import StandardScaler               # Normalize input data

# Create output folder
out = Path("results")                                          # Folder for generated results
out.mkdir(exist_ok=True)                                       # Create folder if it does not exist

# Load dataset
digits = load_digits()                                         # Load 1797 handwritten digit images
X, y = digits.data, digits.target                              # X = pixel features, y = correct digit labels
print("Images:", len(digits.images), "| Image size:", digits.images.shape[1:], "| Features:", X.shape[1])
print("Classes:", np.unique(y))                                # Display classes from 0 to 9

# Display one example of each digit
fig, axes = plt.subplots(2, 5, figsize=(10, 4))                # Create a grid of 2 rows and 5 columns
for d, ax in enumerate(axes.flat):                             # Loop through digits 0 to 9
    i = np.flatnonzero(y == d)[0]                              # Find the first image of digit d
    ax.imshow(digits.images[i], cmap="gray")                   # Display image in grayscale
    ax.set_title(str(d))                                       # Display digit label
    ax.axis("off")                                             # Hide axes
fig.tight_layout()                                             # Adjust spacing
fig.savefig(out / "digit_examples.png", dpi=300)               # Save example images
plt.show()                                                     # Display images

# Split dataset into training and testing
Xtr, Xte, ytr, yte = train_test_split(                         # Divide dataset
    X, y, test_size=0.20, random_state=42, stratify=y)          # 80% training, 20% testing
print("Training samples:", len(Xtr), "| Test samples:", len(Xte))

# Create neural network model
model = make_pipeline(                                         # Create a processing pipeline
    StandardScaler(),                                          # Normalize pixel values
    MLPClassifier(                                              # Create multilayer perceptron
        hidden_layer_sizes=(64, 32),                            # Two hidden layers: 64 and 32 neurons
        activation="relu",                                      # ReLU activation function
        solver="adam",                                          # Adam optimization algorithm
        max_iter=500,                                           # Maximum training iterations
        random_state=42,                                        # Reproducible results
        early_stopping=True))                                   # Stop if validation score stops improving

# Train the neural network
print("Training...")
model.fit(Xtr, ytr)                                            # Train using training images and labels

# Predict digits
pred = model.predict(Xte)                                      # Predict digits for test images

# Evaluate model
print("Accuracy:", round(accuracy_score(yte, pred), 4))        # Calculate classification accuracy
print(classification_report(yte, pred, zero_division=0))       # Display precision, recall and F1-score

# Display and save confusion matrix
fig, ax = plt.subplots(figsize=(8, 7))                         # Create graph
ConfusionMatrixDisplay.from_predictions(                       # Compare actual and predicted digits
    yte, pred, ax=ax, cmap="Blues", values_format="d")           # Display integer counts in blue
fig.tight_layout()                                             # Adjust graph layout
fig.savefig(out / "confusion_matrix.png", dpi=300)              # Save confusion matrix
plt.show()                                                     # Display confusion matrix

# Find incorrectly classified images
errors = np.flatnonzero(yte != pred)                           # Find positions of wrong predictions
print("Misclassified:", len(errors))                           # Display number of errors
for i in errors[:10]:                                          # Display at most 10 errors
    print("True:", yte[i], "Predicted:", pred[i])              # Show actual and predicted digits
