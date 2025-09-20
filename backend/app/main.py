from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from datetime import datetime
from typing import Dict
import uvicorn

from .model_utils import analyzer

app = FastAPI(
    title="BERT Sentiment Analysis API",
    description="API for sentiment analysis using fine-tuned BERT model",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)


class TextRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    sentiment: str
    confidence: float
    probabilities: Dict[str, float]
    text_length: int
    cleaned_text: str


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    model_loaded: bool
    model_info: Dict


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    success = analyzer.load_model()
    if not success:
        raise RuntimeError("Failed to load model on startup")


@app.get("/", include_in_schema=False)
async def root():
    return {
        "message": "BERT Sentiment Analysis API",
        "endpoints": {
            "docs": "/docs",
            "predict": "/predict",
            "health": "/health",
            "model_info": "/model-info"
        }
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_sentiment(request: TextRequest):
    """
    Predict sentiment for input text

    - **text**: Text to analyze (min 2 characters)
    """
    if not request.text or len(request.text.strip()) < 2:
        raise HTTPException(
            status_code=400,
            detail="Text must be at least 2 characters long"
        )

    try:
        result = analyzer.predict(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API and model health"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": analyzer.is_loaded,
        "model_info": analyzer.get_model_info()
    }


@app.get("/model-info")
async def model_info():
    """Get detailed information about the loaded model"""
    return analyzer.get_model_info()


@app.get("/debug/predict/{text}")
async def debug_predict(text: str):
    """Debug endpoint for quick testing"""
    try:
        result = analyzer.predict(text)
        return {
            "input": text,
            "result": result
        }
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)