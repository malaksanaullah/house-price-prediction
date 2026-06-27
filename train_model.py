import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

# Load dataset
data = pd.read_csv("housing.csv")

# Features and target
X = data[['area', 'bedrooms', 'bathrooms', 'stories', 'parking']]
y = data['price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Models dictionary
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(),
    "Support Vector Regressor": SVR()
}

# Store accuracy
results = []

# Train models
for name, model in models.items():

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Accuracy
    score = r2_score(y_test, predictions)

    # Save result
    results.append(f"{name}: {score:.4f}")

    # Save model
    filename = name.lower().replace(" ", "_") + ".pkl"

    pickle.dump(model, open(filename, "wb"))

    print(f"{name} trained successfully")
    print(f"Accuracy: {score:.4f}")
    print("-" * 40)

# Save accuracy file
with open("accuracy.txt", "w") as f:
    for item in results:
        f.write(item + "\n")

print("All models trained successfully")