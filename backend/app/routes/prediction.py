
from fastapi import APIRouter, HTTPException

from app.schemas.code_schema import CodeRequest
from app.schemas.prediction_schema import PredictionResponse
from app.services.prediction_service import prediction_service


router = APIRouter(
    prefix="/api/v1",
    tags=["Code Prediction"]
)


# Language and file extension mapping
LANGUAGE_EXTENSIONS = {
    "python": "py",
    "java": "java",
    "c": "c",
    "c++": "cpp",
    "cpp": "cpp",
    "javascript": "js",
    "js": "js"
}


@router.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict_code(request: CodeRequest):

    try:

        code = request.code

        language = (
            request.language or "python"
        ).strip().lower()

        if language not in LANGUAGE_EXTENSIONS:

            raise ValueError(
                f"Unsupported language: {language}"
            )

        extension = LANGUAGE_EXTENSIONS[language]

        filename = f"pasted_code.{extension}"

        result = prediction_service.predict_code(
            code=code,
            language=language,
            filename=filename
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        print(f"Prediction error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please check the backend logs."
        )
