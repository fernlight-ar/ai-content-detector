
import json
from pathlib import Path


# Support both direct execution and FastAPI package imports
try:
    from .feature_extraction import CharacterTfidfVectorizer
    from .sparse_logistic_regression import SparseLogisticRegression

except ImportError:
    from feature_extraction import CharacterTfidfVectorizer
    from sparse_logistic_regression import SparseLogisticRegression


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BACKEND_DIR / "models" / "improved_python"

MODEL_PATH = MODEL_DIR / "python_model.json"

VECTORIZER_PATH = MODEL_DIR / "python_vectorizer.json"


# --------------------------------------------------
# IMPROVED CODE PREDICTOR
# --------------------------------------------------

class ImprovedCodePredictor:

    def __init__(self):

        self.model = None
        self.vectorizer = None

        # Load trained model and vectorizer
        self.load_model()

    # --------------------------------------------------
    # LOAD TRAINED MODEL
    # --------------------------------------------------

    def load_model(self):

        if not MODEL_PATH.exists():

            raise FileNotFoundError(
                f"Trained model not found: {MODEL_PATH}"
            )

        if not VECTORIZER_PATH.exists():

            raise FileNotFoundError(
                f"TF-IDF vectorizer not found: {VECTORIZER_PATH}"
            )

        # Load Logistic Regression model
        self.model = SparseLogisticRegression.load(
            MODEL_PATH
        )

        # Read saved vectorizer
        with open(
            VECTORIZER_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            vectorizer_data = json.load(file)

        # Reconstruct the trained vectorizer
        self.vectorizer = CharacterTfidfVectorizer(

            ngram_range=tuple(
                vectorizer_data["ngram_range"]
            ),

            max_features=vectorizer_data["max_features"],

            min_df=vectorizer_data["min_df"]
        )

        # Restore vocabulary
        self.vectorizer.vocabulary = {

            gram: int(index)

            for gram, index in
            vectorizer_data["vocabulary"].items()
        }

        # Restore IDF values
        self.vectorizer.idf_values = {

            int(index): float(value)

            for index, value in
            vectorizer_data["idf_values"].items()
        }

        self.vectorizer.is_fitted = bool(
            vectorizer_data["is_fitted"]
        )

        # Validate loaded components
        if not self.model.is_fitted:

            raise ValueError(
                "The Logistic Regression model is not trained."
            )

        if not self.vectorizer.is_fitted:

            raise ValueError(
                "The TF-IDF vectorizer is not fitted."
            )

        print(
            "Improved Python model loaded successfully!"
        )

        print(
            "TF-IDF vectorizer loaded successfully!"
        )

    # --------------------------------------------------
    # PREDICT SOURCE CODE
    # --------------------------------------------------

    def predict(self, code):

        # Validate input
        if not isinstance(code, str):

            raise TypeError(
                "Source code must be a string."
            )

        if not code.strip():

            raise ValueError(
                "Source code cannot be empty."
            )

        # Convert source code into TF-IDF features
        features = self.vectorizer.transform(
            [code]
        )

        # Get prediction probabilities
        probabilities = self.model.predict_proba_one(
            features[0]
        )

        # Get predicted class
        prediction = self.model.predict_one(
            features[0]
        )

        # Prepare result
        result = {

            "language": "Python",

            "prediction": (
                "AI-like"
                if prediction == "ai"
                else "Human-like"
            ),

            "ai_score": round(
                probabilities["ai"] * 100,
                2
            ),

            "human_score": round(
                probabilities["human"] * 100,
                2
            ),

            "model": (
                "Improved Python Logistic Regression"
            ),

            "disclaimer": (
                "These are experimental classifier scores, "
                "not verified probabilities of authorship. "
                "The model cannot establish who actually wrote "
                "the submitted code."
            )
        }

        return result


# --------------------------------------------------
# TESTING
# --------------------------------------------------

if __name__ == "__main__":

    try:

        predictor = ImprovedCodePredictor()

        sample_code = """
def calculate_total(price, quantity):

    total = price * quantity

    return total


result = calculate_total(100, 5)

print(result)
"""

        result = predictor.predict(sample_code)

        print(
            "\n========== IMPROVED PREDICTION REPORT =========="
        )

        for key, value in result.items():

            print(f"{key}: {value}")

        print(
            "\nIMPROVED PREDICTION TEST COMPLETED!"
        )

    except Exception as error:

        print("\nPREDICTION ERROR:")
        print(error)

