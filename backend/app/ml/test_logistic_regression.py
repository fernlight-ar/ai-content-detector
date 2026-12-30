from pathlib import Path

from sparse_logistic_regression import SparseLogisticRegression


# Sample numerical training data
X_train = [
    {0: 1.0},
    {0: 0.9},
    {0: 0.8},
    {0: 1.2},
    {1: 1.0},
    {1: 0.9},
    {1: 0.8},
    {1: 1.2}
]

# Expected labels
y_train = [
    "ai",
    "ai",
    "ai",
    "ai",
    "human",
    "human",
    "human",
    "human"
]


# Create the classifier
model = SparseLogisticRegression(
    learning_rate=0.1,
    epochs=100,
    random_state=42
)


# Train the classifier
print("\n========== MODEL TRAINING ==========")

model.fit(X_train, y_train)


# Test predictions
print("\n========== MODEL PREDICTIONS ==========")

test_samples = [
    {0: 1.0},
    {1: 1.0}
]

expected_labels = ["ai", "human"]

for index, sample in enumerate(test_samples):

    prediction = model.predict_one(sample)

    probabilities = model.predict_proba_one(sample)

    print(f"\nTest Sample {index + 1}")

    print("Expected:", expected_labels[index])
    print("Predicted:", prediction)

    print(
        "AI Probability:",
        round(probabilities["ai"] * 100, 2), "%"
    )

    print(
        "Human Probability:",
        round(probabilities["human"] * 100, 2), "%"
    )


# Test model saving
model_path = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "test_logistic_regression.json"
)

model.save(model_path)


# Test model loading
loaded_model = SparseLogisticRegression.load(model_path)

print("\n========== MODEL LOADING TEST ==========")

print("Loaded model successfully!")

print(
    "AI Test Prediction:",
    loaded_model.predict_one({0: 1.0})
)

print(
    "Human Test Prediction:",
    loaded_model.predict_one({1: 1.0})
)

print("\nLOGISTIC REGRESSION TEST COMPLETED!")