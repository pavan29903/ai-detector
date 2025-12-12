from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline


app = FastAPI(title="AI Detection API")

detector = pipeline("text-classification", model="Hello-SimpleAI/chatgpt-detector-roberta")

class FraudCheckRequest(BaseModel):
    text: str

@app.post("/detect")
async def detect_fraud(request: FraudCheckRequest):
    if not request.text:
        raise HTTPException(status_code=400, detail="Text cannot empty")


    try:
        result = detector(request.text)
        prediction = result[0]
        
    
        return {
            "prediction": prediction['label'],
            "confidence": f"{round(prediction['score'] * 100, 2)}%"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/")
def home():
    return {"message": "AI dectector"}