# backend.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from ai_agent import get_response

Allowed_Model_Names = [
    "llama3-70b-8192",
    "mixtral-8x7b-32768",
    "llama-3.3-70b-versatile",  # Fixed spelling
    "gpt-4o-mini",
    "gpt-4o",  # Added for completeness
]

class RequestState(BaseModel):
    model_name: str
    model_provider: str  # "Groq" or "OpenAI"
    system_prompt: str = "You are a helpful and friendly AI assistant."
    messages: List[str]
    allow_search: bool = False

app = FastAPI(title="LangGraph ReAct Agent API")

@app.post("/chat")
async def chat_endpoint(request: RequestState):
    if request.model_name not in Allowed_Model_Names:
        raise HTTPException(status_code=400, detail="Invalid model name.")

    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages cannot be empty.")

    query = request.messages[-1]

    try:
        response = get_response(
            llm_id=request.model_name,
            query=query,
            allow_search=request.allow_search,
            system_prompt=request.system_prompt,
            provider=request.model_provider
        )
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=9999)