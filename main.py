import os
import uuid
import httpx
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, Column, String, Text, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="CA AI Dashboard API")

# ── Database Setup ────────────────────────────────────────────
DATABASE_URL = "sqlite:///./ca_chat.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class ChatHistory(Base):
    __tablename__ = "chat_history"
    id          = Column(String,   primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id  = Column(String,   index=True)
    tool_name   = Column(String)
    role        = Column(String)   # 'user' or 'bot'
    message     = Column(Text)
    timestamp   = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(engine)

# ── Gemini Config ─────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_URL     = "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"

# ── Routes ───────────────────────────────────────────────────

@app.post("/api/chat")
async def chat(request: Request):
    body       = await request.json()
    message    = body.get("message", "").strip()
    tool       = body.get("tool", "CA AI Tools")
    session_id = body.get("session_id") or str(uuid.uuid4())

    if not message:
        return JSONResponse({"error": "Empty message"}, status_code=400)

    # Save user message to DB
    db = SessionLocal()
    db.add(ChatHistory(session_id=session_id, tool_name=tool, role="user", message=message))
    db.commit()

    # Call Gemini
    bot_reply = "Sorry, I could not get a response. Please try again."
    try:
        sys_prompt = (
            f"You are a professional Chartered Accountant AI assistant. "
            f"The user is viewing the '{tool}' tool on the CA AI Dashboard. "
            f"Answer their question accurately, concisely and professionally. "
            f"Use Indian tax law context (Income Tax Act 1961, GST, Companies Act etc.)."
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{GEMINI_URL}?key={GEMINI_API_KEY}",
                json={
                    "system_instruction": {"parts": {"text": sys_prompt}},
                    "contents":           [{"parts": [{"text": message}]}]
                }
            )
        data = resp.json()
        if "error" in data:
            bot_reply = f"AI Error: {data['error']['message']}"
        else:
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
            # Strip markdown bold/italic for plain chat UI
            bot_reply = raw.replace("**", "").replace("*", "- ").strip()
    except Exception as e:
        bot_reply = f"Server error contacting AI: {str(e)}"

    # Save bot reply
    db.add(ChatHistory(session_id=session_id, tool_name=tool, role="bot", message=bot_reply))
    db.commit()
    db.close()

    return JSONResponse({"reply": bot_reply, "session_id": session_id})


@app.get("/api/history")
async def history(session_id: str):
    if not session_id:
        return []
    db   = SessionLocal()
    rows = (
        db.query(ChatHistory)
        .filter(ChatHistory.session_id == session_id)
        .order_by(ChatHistory.timestamp.desc())
        .limit(40)
        .all()
    )
    db.close()
    return [
        {"role": r.role, "message": r.message, "tool": r.tool_name, "ts": str(r.timestamp)}
        for r in reversed(rows)
    ]


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "CA AI Dashboard"}


# ── Serve static dashboard HTML ────────────────────────────────
# This MUST be last so API routes take priority
app.mount("/", StaticFiles(directory="static", html=True), name="static")
