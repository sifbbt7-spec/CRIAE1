
import numpy as np                                      # Numerical calculations
import matplotlib.pyplot as plt                        # Plot graphs
from sklearn.linear_model import LinearRegression      # Linear Regression model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score # Evaluation metrics
from sklearn.model_selection import train_test_split   # Split dataset
from sklearn.pipeline import make_pipeline             # Combine preprocessing and model
from sklearn.preprocessing import StandardScaler       # Standardize features

# 1. DATASET
X = np.array([[45,1,25],[52,1,18],[60,2,15],[65,2,12],[70,2,10],[75,2,8],
[80,3,12],[85,3,7],[90,3,5],[95,3,8],[100,3,4],[105,3,6],
[110,4,5],[115,4,3],[120,4,2],[125,4,4],[130,4,1],[55,2,30],
[72,2,20],[98,3,15],[88,2,2],[140,4,8],[150,5,5],[160,5,3]], dtype=float) # Input features

rng = np.random.default_rng(7)                          # Initialize random generator
y = 1.7*X[:,0] + 12*X[:,1] - 0.8*X[:,2] + rng.normal(0,12,len(X)) # Generate apartment prices

# 2. TRAINING AND TESTING
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.25,random_state=42) # Split 75% training and 25% testing
model = make_pipeline(StandardScaler(),LinearRegression()) # Standardize data and create model
model.fit(Xtr,ytr)                                       # Train model
pred = model.predict(Xte)                                # Predict test prices

# 3. EVALUATION
print("Training:",len(Xtr),"Testing:",len(Xte))           # Display sample counts
print(f"MAE: {mean_absolute_error(yte,pred):.2f}")        # Calculate Mean Absolute Error
print(f"RMSE: {np.sqrt(mean_squared_error(yte,pred)):.2f}") # Calculate Root Mean Squared Error
print(f"R2: {r2_score(yte,pred):.3f}")                    # Calculate R-squared

for a,p in zip(yte,pred):                                # Compare actual and predicted prices
    print(f"Actual {a:7.2f} | Predicted {p:7.2f}")       # Display comparison

# 4. NEW APARTMENT PREDICTION
new = model.predict(np.array([[90,3,5]],dtype=float))[0] # Predict price for a 90 m² apartment
print(f"Estimated price: {new:.2f} thousand units")      # Display predicted price

# 5. VISUALIZATION
plt.figure(figsize=(7,6))                                # Create figure
plt.scatter(yte,pred)                                    # Plot actual vs predicted prices
lo,hi = min(yte.min(),pred.min()),max(yte.max(),pred.max()) # Find graph limits
plt.plot([lo,hi],[lo,hi],"--")                           # Draw ideal prediction line
plt.xlabel("Actual price (thousand units)")              # Label X-axis
plt.ylabel("Predicted price (thousand units)")           # Label Y-axis
plt.title("Actual vs Predicted Apartment Prices")        # Set graph title
plt.tight_layout()                                       # Adjust graph layout
plt.savefig("apartment_actual_vs_predicted.png",dpi=300) # Save graph
plt.show()                                               # Display graph
