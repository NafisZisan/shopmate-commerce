"""ShopMate AI chat: keeps the ChatterMate key on the server."""
import os
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatIn(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=12)


SYSTEM = ("You are ShopMate's shopping assistant for a demo store. "
          "Never invent order details, prices, stock or policies.")


@app.post("/api/chat")
async def chat(body: ChatIn):
    key = os.getenv("CHATTERMATE_API_KEY")
    if not key:
        raise HTTPException(503, "CHATTERMATE_API_KEY is not set")
    url = (os.getenv("CHATTERMATE_BASE_URL", "https://api.chattermate.ai").rstrip("/")
           + os.getenv("CHATTERMATE_CHAT_PATH", "/v1/chat/completions"))
    header = os.getenv("CHATTERMATE_AUTH_HEADER", "Authorization")
    prefix = os.getenv("CHATTERMATE_AUTH_PREFIX", "Bearer ")
    payload = {
        "model": os.getenv("CHATTERMATE_MODEL", "auto"),
        "messages": [{"role": "system", "content": SYSTEM}]
        + [m.model_dump() for m in body.messages],
        "stream": False,
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(url, json=payload, headers={header: prefix + key})
            r.raise_for_status()
            return {"reply": r.json()["choices"][0]["message"]["content"]}
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        print(f"ChatterMate error: {exc!r}")
        raise HTTPException(502, "The assistant is unavailable right now")
