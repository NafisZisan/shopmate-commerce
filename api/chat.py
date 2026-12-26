"""Sends website chat messages to a published ChatterMate agent."""
import os

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    previous_response_id: str | None = Field(default=None, max_length=200)


@app.post("/api/chat")
async def chat(body: ChatIn):
    key = os.getenv("CHATTERMATE_API_KEY")
    agent = os.getenv("CHATTERMATE_AGENT_ID")
    if not key or not agent:
        raise HTTPException(503, "Chat is not configured yet")
    payload = {"input": body.message}
    if body.previous_response_id:
        payload["previous_response_id"] = body.previous_response_id
    url = f"https://api.chattermate.ai/api/v1/agents/{agent}/responses"
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(url, json=payload, headers={"Authorization": f"Bearer {key}"})
            r.raise_for_status()
            data = r.json()
            reply = "".join(
                part.get("text", "")
                for item in data.get("output", [])
                for part in item.get("content", [])
                if part.get("type") == "output_text"
            )
            if not reply:
                raise ValueError("no text in reply")
            return {"reply": reply, "id": data.get("id")}
    except httpx.HTTPStatusError as exc:
        print(f"ChatterMate {exc.response.status_code}: {exc.response.text[:500]}")
        raise HTTPException(502, f"Assistant error {exc.response.status_code}")
    except (httpx.HTTPError, ValueError, AttributeError, TypeError) as exc:
        print(f"ChatterMate error: {exc!r}")
        raise HTTPException(502, "The assistant is unavailable right now")
