from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline


app = FastAPI(title="Simple Fraud Detection API")

print("Loading model... this may take a moment on first run.")
detector = pipeline("text-classification", model="Hello-SimpleAI/chatgpt-detector-roberta")

class FraudCheckRequest(BaseModel):
    text: str

@app.post("/detect")
async def detect_fraud(request: FraudCheckRequest):
    """
    Analyzes text to determine if it is Human or AI generated.
    """
    if not request.text:
        raise HTTPException(status_code=400, detail="Text field cannot be empty")


    try:
        result = detector(request.text)
        prediction = result[0]
        
    
        return {
            # "status": "success",
            "prediction": prediction['label'],
            "confidence": f"{round(prediction['score'] * 100, 2)}%"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/")
def home():
    return {"message": "fraud dectector"}