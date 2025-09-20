from transformers import BertTokenizer, BertForSequenceClassification
import torch
import re
from typing import Dict, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    """BERT-based sentiment analysis model"""
    def __init__(self, model_path: str = "/app/model/best_model"):
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.is_loaded = False


    def load_model(self) -> bool:
        """Load model and tokenizer"""
        try:
            logger.info(f"Loading model from {self.model_path}")
            self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.model.eval()
            self.is_loaded = True
            logger.info("✅ Model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            self.is_loaded = False
            return False

    def clean_text(self, text: str) -> str:
        """Clean and preprocess text for BERT"""
        if not text or not isinstance(text, str):
            return ""  # Возвращаем пустую строку вместо None

        # Keep only sentiment-relevant characters
        text = re.sub(r"[^a-zA-Z0-9!?.,'\-]", " ", text)
        return ' '.join(text.split()).lower()

    def predict(self, text: str) -> Dict:
        """Predict sentiment for given text"""
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded")

        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            # Clean and preprocess
            cleaned_text = self.clean_text(text)

            # Tokenize - ПРАВИЛЬНЫЙ ВЫЗОВ
            # Явно указываем text, а не передаем как позиционный аргумент
            inputs = self.tokenizer(
                text=cleaned_text,  # Явно указываем параметр text
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            )

            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=1)
                confidence, prediction = torch.max(probabilities, dim=1)

            return {
                "sentiment": "positive" if prediction.item() == 1 else "negative",
                "confidence": round(confidence.item(), 4),
                "probabilities": {
                    "negative": round(probabilities[0][0].item(), 4),
                    "positive": round(probabilities[0][1].item(), 4)
                },
                "text_length": len(text),
                "cleaned_text": cleaned_text
            }

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise


    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        if not self.is_loaded:
            return {"status": "not_loaded"}

        return {
            "status": "loaded",
            "model_type": "BERT-base-uncased",
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "model_path": self.model_path,
            "vocab_size": self.tokenizer.vocab_size
        }


# Global model instance
analyzer = SentimentAnalyzer()