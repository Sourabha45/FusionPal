from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from config import APP_NAME

class ChatRequest(BaseModel):
    question: str

def create_app(assistant):
    app=FastAPI(title=APP_NAME)
    @app.get("/health")
    def health():
        return {"status":"ok","app":APP_NAME}
    @app.post("/chat")
    def chat(request:ChatRequest):
        try:
            return assistant.answer(request.question)
        except ValueError:
            raise HTTPException(status_code=400,detail="Question must not be empty")
    return app
