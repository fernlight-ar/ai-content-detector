
from app.ml.improved_model_prediction import ImprovedCodePredictor
from app.ml.model_prediction import CodePredictor
from app.ml.javascript_model_prediction import JavaScriptCodePredictor


class PredictionService:

    def __init__(self):

        self.improved_predictor = None
        self.legacy_predictor = None
        self.javascript_predictor = None

    # Load improved Python model
    def load_python_predictor(self):

        if self.improved_predictor is None:
            self.improved_predictor = ImprovedCodePredictor()

        return self.improved_predictor

    # Load JavaScript model
    def load_javascript_predictor(self):

        if self.javascript_predictor is None:
            self.javascript_predictor = JavaScriptCodePredictor()

        return self.javascript_predictor

    # Load older language-specific models
    def load_legacy_predictor(self):

        if self.legacy_predictor is None:
            self.legacy_predictor = CodePredictor()

        return self.legacy_predictor

    # Analyse submitted source code
    def predict_code(
        self,
        code,
        language="python",
        filename=None
    ):

        if not isinstance(code, str) or not code.strip():
            raise ValueError("Source code cannot be empty.")

        normalized_language = (
            language or "python"
        ).strip().lower()

        supported_languages = {
            "python": ("Python", "py"),
            "java": ("Java", "java"),
            "c": ("C", "c"),
            "c++": ("C++", "cpp"),
            "cpp": ("C++", "cpp"),
            "javascript": ("JavaScript", "js"),
            "js": ("JavaScript", "js")
        }

        if normalized_language not in supported_languages:
            raise ValueError(
                f"Unsupported language: {language}"
            )

        display_name, extension = supported_languages[
            normalized_language
        ]

        # Select the appropriate model
        if normalized_language == "python":

            predictor = self.load_python_predictor()
            result = predictor.predict(code)

            model_note = "Improved Python model."

        elif normalized_language in ("javascript", "js"):

            predictor = self.load_javascript_predictor()
            result = predictor.predict(code)

            model_note = "Experimental JavaScript model."

        else:

            predictor = self.load_legacy_predictor()

            model_language = (
                "c++" if normalized_language == "cpp"
                else normalized_language
            )

            result = predictor.predict(
                code,
                model_language
            )

            model_note = (
                "Older experimental model. "
                "Its evaluation may be affected by dataset bias."
            )

        return {
            "filename": filename or f"pasted_code.{extension}",
            "language": display_name,

            "prediction": (
                "AI-generated"
                if result["prediction"] == "AI-like"
                else "Human-written"
            ),

            "ai_likelihood": result["ai_score"],
            "human_likelihood": result["human_score"],

            "explanation": (
                model_note + " "
                "These are experimental classifier scores, "
                "not verified authorship probabilities."
            )
        }


# Create reusable service instance
prediction_service = PredictionService()
