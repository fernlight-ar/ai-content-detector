import json
from pathlib import Path

# Support both FastAPI and direct execution
try:
    from .feature_extraction import CharacterTfidfVectorizer
    from .sparse_logistic_regression import SparseLogisticRegression

except ImportError:
    from feature_extraction import CharacterTfidfVectorizer
    from sparse_logistic_regression import SparseLogisticRegression


# --------------------------------------------------
# MODEL DIRECTORY
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BACKEND_DIR / "models"


# --------------------------------------------------
# SUPPORTED LANGUAGES
# --------------------------------------------------

SUPPORTED_LANGUAGES = {
    "python": "python",
    "java": "java",
    "c": "c",
    "c++": "c++"
}


# --------------------------------------------------
# CODE PREDICTOR
# --------------------------------------------------

class CodePredictor:

    def __init__(self):

        self.model_cache = {}

    # --------------------------------------------------
    # LOAD LANGUAGE MODEL
    # --------------------------------------------------

    def load_language_model(self, language):

        language_key = language.strip().lower()

        if language_key not in SUPPORTED_LANGUAGES:

            raise ValueError(
                f"Unsupported programming language: {language}"
            )

        # Return cached model if already loaded
        if language_key in self.model_cache:

            return self.model_cache[language_key]

        # Model paths
        model_path = (
            MODEL_DIR / f"{language_key}_model.json"
        )

        vectorizer_path = (
            MODEL_DIR / f"{language_key}_vectorizer.json"
        )

        # Check model availability
        if not model_path.exists():

            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        if not vectorizer_path.exists():

            raise FileNotFoundError(
                f"Vectorizer not found: {vectorizer_path}"
            )

        # Load trained classifier
        model = SparseLogisticRegression.load(
            model_path
        )

        # Load vectorizer configuration
        with open(
            vectorizer_path,
            "r",
            encoding="utf-8"
        ) as file:

            vectorizer_data = json.load(file)

        # Reconstruct fitted vectorizer
        vectorizer = CharacterTfidfVectorizer(

            ngram_range=tuple(
                vectorizer_data["ngram_range"]
            ),

            max_features=vectorizer_data["max_features"],

            min_df=vectorizer_data["min_df"]
        )

        # Restore vocabulary
        vectorizer.vocabulary = {

            gram: int(index)

            for gram, index in
            vectorizer_data["vocabulary"].items()
        }

        # Restore IDF values
        vectorizer.idf_values = {

            int(key): float(value)

            for key, value in
            vectorizer_data["idf_values"].items()
        }

        vectorizer.is_fitted = True

        # Store model in cache
        self.model_cache[language_key] = {

            "model": model,

            "vectorizer": vectorizer
        }

        return self.model_cache[language_key]

    # --------------------------------------------------
    # PREDICT SOURCE CODE
    # --------------------------------------------------

    def predict(self, code, language):

        # Validate source code
        if not isinstance(code, str) or not code.strip():

            raise ValueError(
                "Source code cannot be empty."
            )

        # Load language-specific model
        components = self.load_language_model(
            language
        )

        model = components["model"]

        vectorizer = components["vectorizer"]

        # Convert code into numerical features
        features = vectorizer.transform(
            [code]
        )

        # Generate classification scores
        probabilities = model.predict_proba_one(
            features[0]
        )

        prediction = model.predict_one(
            features[0]
        )

        # Prepare result
        return {

            "language": language,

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

            "explanation": (
                "Experimental model scores based on learned "
                "code patterns. These scores are not verified "
                "authorship probabilities."
            )
        }


# --------------------------------------------------
# TEST PREDICTION
# --------------------------------------------------

if __name__ == "__main__":

    predictor = CodePredictor()

    sample_code = """
def calculate_total(price, quantity):

    total = price * quantity

    return total

print(calculate_total(100, 5))
"""

    result = predictor.predict(

        code=sample_code,

        language="Python"
    )

    print(
        "\n========== CODE PREDICTION REPORT =========="
    )

    for key, value in result.items():

        print(f"{key}: {value}")

    print("\nPREDICTION TEST COMPLETED!")