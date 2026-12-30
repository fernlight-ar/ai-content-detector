import math
import random
import json
from pathlib import Path


class SparseLogisticRegression:

    def __init__(
        self,
        learning_rate=0.05,
        epochs=30,
        l2=0.0001,
        random_state=42
    ):

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.random_state = random_state

        self.weights = {}
        self.bias = 0.0

        self.is_fitted = False

    # Calculate sigmoid probability
    @staticmethod
    def sigmoid(value):

        if value >= 0:
            exp_value = math.exp(-value)
            return 1.0 / (1.0 + exp_value)

        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    # Calculate weighted sum
    def calculate_score(self, features):

        score = self.bias

        for index, value in features.items():

            weight = self.weights.get(index, 0.0)

            score += weight * value

        return score

    # Train the model
    def fit(self, X, y):

        if len(X) != len(y):
            raise ValueError("Features and labels must have equal lengths.")

        if not X:
            raise ValueError("Training dataset cannot be empty.")

        labels = []

        for label in y:

            label = str(label).strip().lower()

            if label == "human":
                labels.append(0)

            elif label == "ai":
                labels.append(1)

            else:
                raise ValueError(f"Invalid label: {label}")

        if len(set(labels)) != 2:
            raise ValueError("Training data must contain both classes.")

        generator = random.Random(self.random_state)

        # Training process
        for epoch in range(self.epochs):

            indices = list(range(len(X)))

            generator.shuffle(indices)

            for sample_index in indices:

                features = X[sample_index]
                actual = labels[sample_index]

                # Calculate prediction
                score = self.calculate_score(features)

                probability = self.sigmoid(score)

                # Calculate prediction error
                error = probability - actual

                # Update feature weights
                for feature_index, feature_value in features.items():

                    old_weight = self.weights.get(
                        feature_index, 0.0
                    )

                    gradient = (
                        error * feature_value
                        + self.l2 * old_weight
                    )

                    new_weight = (
                        old_weight
                        - self.learning_rate * gradient
                    )

                    if abs(new_weight) < 1e-12:
                        self.weights.pop(feature_index, None)
                    else:
                        self.weights[feature_index] = new_weight

                # Update bias
                self.bias -= self.learning_rate * error

            print(
                f"Epoch {epoch + 1}/{self.epochs} completed"
            )

        self.is_fitted = True

        return self

    # Predict probabilities for one code sample
    def predict_proba_one(self, features):

        if not self.is_fitted:
            raise ValueError("Model has not been trained.")

        probability = self.sigmoid(
            self.calculate_score(features)
        )

        return {
            "human": 1.0 - probability,
            "ai": probability
        }

    # Predict class for one code sample
    def predict_one(self, features):

        probabilities = self.predict_proba_one(features)

        if probabilities["ai"] >= 0.5:
            return "ai"

        return "human"

    # Save trained model
    def save(self, file_path):

        if not self.is_fitted:
            raise ValueError("Train the model before saving.")

        data = {
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "random_state": self.random_state,
            "weights": {
                str(key): value
                for key, value in self.weights.items()
            },
            "bias": self.bias,
            "is_fitted": self.is_fitted
        }

        path = Path(file_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(path, "w", encoding="utf-8") as file:

            json.dump(data, file, indent=4)

        print("Model saved:", path)

    # Load trained model
    @classmethod
    def load(cls, file_path):

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        model = cls(
            learning_rate=data["learning_rate"],
            epochs=data["epochs"],
            l2=data["l2"],
            random_state=data["random_state"]
        )

        model.weights = {
            int(key): value
            for key, value in data["weights"].items()
        }

        model.bias = data["bias"]
        model.is_fitted = data["is_fitted"]

        return model