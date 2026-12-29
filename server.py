from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rag.retreval import GeminiUnavailableError, answer_question

app = FastAPI()

class PromptSchema(BaseModel):
    prompt: str = Field(..., min_length=1)

@app.post("/ask")
def handle_user_prompt(payload: PromptSchema):
    if not payload.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must be a non-empty string")
    try:
        search_result = answer_question(question=payload.prompt)
        return {"response": search_result}
    except GeminiUnavailableError as e:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "gemini_unavailable",
                "message": str(e),
                "retry_after_seconds": e.retry_after_seconds,
            },
            headers={"Retry-After": str(e.retry_after_seconds)},
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))