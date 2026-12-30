from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.prediction import router as prediction_router


# Create FastAPI application
app = FastAPI(
    title="AI Content Detector API",
    description="Experimental AI-generated code classification API",
    version="1.0.0"
)


# Configure CORS for local React development
app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]
)


# Register prediction routes
app.include_router(prediction_router)


# Root endpoint
@app.get("/")
def home():

    return {
        "status": "success",
        "message": "AI Content Detector API is running!",
        "version": "1.0.0"
    }


# Health-check endpoint
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "AI Content Detector Backend"
    }