
import json
from pathlib import Path

try:
    from .feature_extraction import CharacterTfidfVectorizer
    from .sparse_logistic_regression import SparseLogisticRegression
except ImportError:
    from feature_extraction import CharacterTfidfVectorizer
    from sparse_logistic_regression import SparseLogisticRegression


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models" / "javascript"


class JavaScriptCodePredictor:

    def __init__(self):

        model_path = MODEL_DIR / "javascript_model.json"
        vectorizer_path = MODEL_DIR / "javascript_vectorizer.json"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        if not vectorizer_path.exists():
            raise FileNotFoundError(
                f"Vectorizer not found: {vectorizer_path}"
            )

        self.model = SparseLogisticRegression.load(str(model_path))

        with open(vectorizer_path, "r", encoding="utf-8") as file:
            vectorizer_data = json.load(file)

        self.vectorizer = CharacterTfidfVectorizer(
            ngram_range=tuple(vectorizer_data["ngram_range"]),
            max_features=vectorizer_data["max_features"],
            min_df=vectorizer_data["min_df"]
        )

        self.vectorizer.vocabulary = vectorizer_data["vocabulary"]

        self.vectorizer.idf_values = {
            int(index): value
            for index, value in vectorizer_data["idf_values"].items()
        }

        self.vectorizer.is_fitted = vectorizer_data["is_fitted"]

    def predict(self, code):

        if not isinstance(code, str) or not code.strip():
            raise ValueError("Please provide valid JavaScript code.")

        features = self.vectorizer.transform([code])[0]

        probabilities = self.model.predict_proba_one(features)

        ai_score = probabilities["ai"] * 100
        human_score = probabilities["human"] * 100

        prediction = (
            "AI-like"
            if ai_score >= human_score
            else "Human-like"
        )

        return {
            "language": "JavaScript",
            "prediction": prediction,
            "ai_score": round(ai_score, 2),
            "human_score": round(human_score, 2),
            "model": "JavaScript Character TF-IDF + Logistic Regression",
            "disclaimer": (
                "Experimental classifier scores, not verified "
                "authorship probabilities."
            )
        }
