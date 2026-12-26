"""Structured output: force JSON, validate with Pydantic, retry on failure."""
from typing import Literal

from pydantic import BaseModel, ValidationError

from common import MODEL, client


class Ticket(BaseModel):
    category: Literal["bug", "billing", "access", "feature", "other"]
    priority: Literal["low", "medium", "high", "critical"]
    summary: str
    needs_human: bool


SYSTEM = ("Classify the support message. Reply with ONLY a JSON object with keys: "
          "category (bug|billing|access|feature|other), priority (low|medium|high|critical), "
          "summary (one line), needs_human (true/false).")
messages = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Prod checkout is down and customers are being double charged!"}]

for attempt in range(3):
    r = client.chat.completions.create(model=MODEL, messages=messages, temperature=0,
                                       response_format={"type": "json_object"})
    raw = r.choices[0].message.content
    try:
        ticket = Ticket.model_validate_json(raw)           # Pydantic = the strict teacher
        print(ticket.model_dump())
        break
    except ValidationError as e:
        print(f"attempt {attempt}: invalid -> asking model to fix")
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Invalid. Fix it. Errors: {e}"}]
