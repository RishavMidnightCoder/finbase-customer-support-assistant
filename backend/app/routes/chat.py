"""Chat endpoints. History is kept in memory and resets when the server restarts."""
import logging
import time
from collections import OrderedDict

from fastapi import APIRouter, HTTPException
from groq import APIError, RateLimitError

from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.services.llm_service import answer_question

router = APIRouter(prefix="/api")
logger = logging.getLogger("uvicorn.error")

MAX_CONVERSATIONS = 200
MAX_TURNS = 3
histories: OrderedDict[str, list[dict]] = OrderedDict()


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> dict:
    started = time.perf_counter()
    history = histories.get(request.conversation_id, [])
    try:
        result = answer_question(request.question, history)
    except RateLimitError:
        raise HTTPException(429, "The assistant is busy. Please try again in a minute.")
    except APIError:
        logger.exception("LLM request failed")
        raise HTTPException(502, "The language model is unavailable. Please try again.")
    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(500, "Something went wrong. Please try again.")

    turn = {"question": request.question, "answer": result["answer"]}
    histories[request.conversation_id] = [*history, turn][-MAX_TURNS:]
    histories.move_to_end(request.conversation_id)
    if len(histories) > MAX_CONVERSATIONS:
        histories.popitem(last=False)

    logger.info("answered in %.2fs grounded=%s", time.perf_counter() - started, result["grounded"])
    return result


@router.delete("/chat/{conversation_id}", status_code=204)
def reset_chat(conversation_id: str) -> None:
    histories.pop(conversation_id, None)