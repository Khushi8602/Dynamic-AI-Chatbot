"""
Dynamic AI Chatbot - single-file FastAPI app (intermediate level).
Features: NLP intent + NER, context memory, sentiment/emotion,
multi-platform formatting, rule-based + FAQ + GPT responses,
self-learning via feedback (Q-values), analytics dashboard.
"""
import os, uuid, sqlite3, json, re, urllib.request, urllib.parse
from dotenv import load_dotenv
load_dotenv()
from datetime import datetime
from typing import Dict, List, Tuple, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn

# ---------- config ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
USE_GPT = os.getenv("USE_GPT", "true").lower() == "true"
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
DB_PATH = os.path.join(os.path.dirname(__file__), "chatbot.db")
MAX_CTX = 8

# ---------- nltk ----------
import nltk
for res in ["punkt", "punkt_tab", "stopwords", "vader_lexicon"]:
    try:
        nltk.data.find(res if "/" in res else f"tokenizers/{res}" if res.startswith("punkt") else f"corpora/{res}" if res=="stopwords" else f"sentiment/{res}")
    except LookupError:
        nltk.download(res, quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
_vader = SentimentIntensityAnalyzer()

# ---------- sklearn intent ----------
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

INTENT_SAMPLES = [
    ("hello","greeting"),("hi","greeting"),("hey","greeting"),("good morning","greeting"),
    ("good evening","greeting"),("how are you","greeting"),
    ("what can you do","capability"),("features","capability"),("abilities","capability"),
    ("help","help"),("i need help","help"),("assist me","help"),("support","help"),
    ("what is your name","identity"),("who are you","identity"),
    ("bye","farewell"),("goodbye","farewell"),("see you","farewell"),
    ("thanks","thanks"),("thank you","thanks"),("thx","thanks"),
    ("weather","weather"),("what is weather","weather"),("temperature","weather"),
    ("tell me a joke","joke"),("joke","joke"),("make me laugh","joke"),
    ("what time is it","time"),("current time","time"),
    ("book a ticket","booking"),("book","booking"),("reserve","booking"),("appointment","booking"),
    ("order food","order"),("i want to buy","order"),("purchase","order"),
    ("refund my money","refund"),("i need a refund","refund"),("return","refund"),
    ("track my order","tracking"),("where is my order","tracking"),("order status","tracking"),
    ("complaint","complaint"),("i have a problem","complaint"),("issue","complaint"),
    ("reset password","account"),("change password","account"),("login issue","account"),
    ("what is ai","faq"),("what is machine learning","faq"),("what is nlp","faq"),
    ("what is fastapi","faq"),("how to reset password","faq"),
]
INTENT_RESPONSES = {
 "greeting":"Hello! How can I assist you today?",
 "capability":"I can answer questions, help with bookings, orders, refunds, tracking, account issues and more.",
 "help":"Sure, I'm here to help. Please describe your issue.",
 "identity":"I'm your Dynamic AI Assistant.",
 "farewell":"Goodbye! Have a great day.",
 "thanks":"You're welcome! Let me know if you need anything else.",
 "weather":"I don't have live weather, but a weather service can help (feature coming soon).",
 "joke":"Why did the AI cross the road? To optimize the other side!",
 "time":"I don't have a clock, but your device shows the current time.",
 "booking":"I can help you book. Share date, destination and preferences.",
 "order":"Sure! What would you like to order?",
 "refund":"I'm sorry to hear that. Please provide your order ID to process a refund.",
 "tracking":"Please share your order/tracking ID and I'll look it up.",
 "complaint":"I'm sorry for the inconvenience. Please describe your complaint.",
 "account":"I can help with account issues. Please verify your identity first.",
 "faq":"", "unknown":"I'm not sure I understood. Could you rephrase?",
}
EXTRA = [("hi there","greeting"),("greetings","greeting"),("good afternoon","greeting"),
 ("help me","help"),("support","help"),("who are you","identity"),("your name","identity"),
 ("bye bye","farewell"),("see ya","farewell"),("thanks a lot","thanks"),("thx","thanks"),
 ("weather","weather"),("is it raining","weather"),("joke","joke"),("funny","joke"),
 ("time","time"),("what time","time"),("book ticket","booking"),("buy","order"),
 ("purchase","order"),("refund","refund"),("return money","refund"),("track order","tracking"),
 ("order status","tracking"),("problem","complaint"),("issue","complaint"),
 ("password","account"),("login","account"),("account","account"),
 ("what is ai","faq"),("what is ml","faq"),("what is nlp","faq"),("what is fastapi","faq")]
INTENT_SAMPLES = INTENT_SAMPLES + EXTRA

_texts = [t for t,_ in INTENT_SAMPLES]
_labels = [l for _,l in INTENT_SAMPLES]
intent_pipeline = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english")),
                           ("clf", LogisticRegression(max_iter=500))])
intent_pipeline.fit(_texts, _labels)

FAQ = {
 "what is ai":"AI (Artificial Intelligence) is the simulation of human intelligence by machines that can learn, reason, and solve problems.",
 "tell me about ai":"AI (Artificial Intelligence) enables machines to learn from data, understand language, recognize patterns, and make decisions.",
 "about ai":"AI (Artificial Intelligence) enables machines to learn from data, understand language, recognize patterns, and make decisions.",
 "what is machine learning":"Machine Learning is a subset of AI where systems learn patterns from data without being explicitly programmed.",
 "what is deep learning":"Deep Learning uses neural networks with many layers to learn complex patterns from large amounts of data.",
 "what is nlp":"NLP (Natural Language Processing) helps computers understand, interpret, and generate human language.",
 "what is a chatbot":"A chatbot is a software application that conducts conversations via text or voice, often powered by AI.",
 "what is fastapi":"FastAPI is a modern, fast web framework for building APIs with Python.",
 "how to reset password":"Go to Settings > Security > Reset Password, or use the 'Forgot Password' link on the login page.",
 "who created you":"I am a Dynamic AI Chatbot built for a data science internship project.",
}

# ---------- NER ----------
ENTITY_PATTERNS = {
 "email": r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
 "phone": r"\+?\d[\d\s\-]{7,}\d",
 "date": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b",
 "order_id": r"\b(?:order|ord|tracking)[\s:#-]*[A-Za-z0-9-]{4,}\b",
 "amount": r"\$\d+(?:\.\d{2})?|\b\d+\s?(?:dollars|usd|rs|inr)\b",
}
CITIES = ["new york","london","paris","delhi","mumbai","bangalore","chennai","hyderabad","tokyo","san francisco","chicago"]

def extract_entities(text):
    ents = {}
    for name, pat in ENTITY_PATTERNS.items():
        m = re.findall(pat, text, flags=re.IGNORECASE)
        if m: ents[name] = list(set(m))
    low = text.lower()
    cities = [c for c in CITIES if c in low]
    if cities: ents["city"] = cities
    caps = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", text)
    if caps:
        ents.setdefault("proper_noun", [])
        for c in caps:
            if c not in ents["proper_noun"]: ents["proper_noun"].append(c)
    return ents

# ---------- memory ----------
class Memory:
    def __init__(self, max_turns=MAX_CTX):
        self.max_turns = max_turns
        self.store = {}
    def add(self, sid, role, content):
        self.store.setdefault(sid, [])
        self.store[sid].append({"role":role,"content":content})
        if len(self.store[sid]) > self.max_turns*2:
            self.store[sid] = self.store[sid][-self.max_turns*2:]
    def get(self, sid): return self.store.get(sid, [])
    def clear(self, sid): self.store.pop(sid, None)
memory = Memory()

def predict_intent(text):
    proba = intent_pipeline.predict_proba([text])[0]
    idx = proba.argmax()
    label, conf = str(intent_pipeline.classes_[idx]), float(proba[idx])
    if conf < 0.12:
        low = text.lower()
        km = {"greeting":["hi","hello","hey","morning","evening"],
         "farewell":["bye","goodbye","see you","later"],
         "thanks":["thank","thanks","thx"],
         "joke":["joke","laugh","funny"],
         "weather":["weather","rain","sunny","temperature"],
         "time":["time","clock","hour"],
         "booking":["book","reserve","appointment"],
         "order":["order","buy","purchase"],
         "refund":["refund","money back","return"],
         "tracking":["track","where is","status"],
         "complaint":["complaint","problem","issue","bad"],
         "account":["password","login","account","signup"],
         "help":["help","assist","support"],
         "identity":["who are you","your name","what are you"],
         "capability":["what can you","capabilities","features"]}
        for intent, kws in km.items():
            if any(k in low for k in kws): return intent, 0.5
        return "unknown", conf
    return label, conf

# ---------- sentiment ----------
POSITIVE_WORDS = {"happy","great","good","love","awesome","excellent","thanks","nice","fantastic"}
NEGATIVE_WORDS = {"sad","bad","angry","hate","terrible","awful","upset","frustrated","annoyed","worst"}
EMOTION_KW = {"joy":["happy","great","love","awesome","excited","delighted"],
 "anger":["angry","furious","hate","annoyed","mad"],
 "sadness":["sad","depressed","unhappy","upset","disappointed"],
 "fear":["scared","afraid","worried","anxious","nervous"],
 "surprise":["wow","surprised","amazed","shocked"]}

def analyze_sentiment(text):
    try:
        score = _vader.polarity_scores(text)["compound"]
    except Exception:
        low = text.lower()
        pos = sum(1 for w in POSITIVE_WORDS if w in low)
        neg = sum(1 for w in NEGATIVE_WORDS if w in low)
        tot = pos+neg
        score = (pos-neg)/tot if tot else 0.0
    if score >= 0.2: return "positive", float(score)
    if score <= -0.2: return "negative", float(score)
    return "neutral", float(score)

def detect_emotion(text):
    low = text.lower()
    best, bc = "neutral", 0
    for emo, kws in EMOTION_KW.items():
        c = sum(1 for k in kws if k in low)
        if c > bc: bc, best = c, emo
    if bc == 0:
        label,_ = analyze_sentiment(text)
        if label=="positive": return "joy"
        if label=="negative": return "sadness"
        return "neutral"
    return best

# ---------- db ----------
def init_db():
    c = sqlite3.connect(DB_PATH)
    c.executescript("""
    CREATE TABLE IF NOT EXISTS interactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, user_id TEXT, platform TEXT,
        user_message TEXT, bot_reply TEXT, intent TEXT, sentiment TEXT, sentiment_score REAL,
        emotion TEXT, confidence REAL, timestamp TEXT);
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, message_id INTEGER,
        rating INTEGER, comment TEXT, timestamp TEXT);
    CREATE TABLE IF NOT EXISTS q_values (key TEXT PRIMARY KEY, value REAL);
    """)
    c.commit(); c.close()
init_db()

def db(): 
    c = sqlite3.connect(DB_PATH); c.row_factory = sqlite3.Row; return c

def log_interaction(sid, uid, platform, um, br, intent, sentiment, score, emotion, conf):
    c = db()
    cur = c.execute("""INSERT INTO interactions (session_id,user_id,platform,user_message,bot_reply,
        intent,sentiment,sentiment_score,emotion,confidence,timestamp) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (sid,uid,platform,um,br,intent,sentiment,score,emotion,conf,datetime.utcnow().isoformat()))
    c.commit(); rid = cur.lastrowid; c.close(); return rid

def log_feedback(sid, mid, rating, comment=None):
    c = db()
    c.execute("INSERT INTO feedback (session_id,message_id,rating,comment,timestamp) VALUES (?,?,?,?,?)",
              (sid,mid,rating,comment,datetime.utcnow().isoformat()))
    c.commit(); c.close()
    if mid: update_q(mid, rating)

def update_q(mid, rating):
    c = db()
    row = c.execute("SELECT intent FROM interactions WHERE id=?", (mid,)).fetchone()
    c.close()
    if not row: return
    intent = row["intent"]
    key = f"intent:{intent}"
    reward = (rating-3)/2.0
    c = db()
    r = c.execute("SELECT value FROM q_values WHERE key=?", (key,)).fetchone()
    old = r["value"] if r else 0.0
    new = old + 0.1*(reward-old)
    c.execute("INSERT OR REPLACE INTO q_values (key,value) VALUES (?,?)", (key,new))
    c.commit(); c.close()

def get_q(key):
    c = db(); r = c.execute("SELECT value FROM q_values WHERE key=?", (key,)).fetchone(); c.close()
    return float(r["value"]) if r else 0.0

def get_analytics():
    c = db()
    total = c.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
    users = c.execute("SELECT COUNT(DISTINCT user_id) FROM interactions").fetchone()[0]
    avg = c.execute("SELECT AVG(sentiment_score) FROM interactions").fetchone()[0] or 0.0
    intents = c.execute("SELECT intent,COUNT(*) cnt FROM interactions GROUP BY intent ORDER BY cnt DESC LIMIT 10").fetchall()
    plats = c.execute("SELECT platform,COUNT(*) cnt FROM interactions GROUP BY platform").fetchall()
    fb = c.execute("SELECT AVG(rating) FROM feedback").fetchone()[0]
    eff = (fb-1)/4.0 if fb is not None else 0.5
    recent = c.execute("SELECT * FROM interactions ORDER BY id DESC LIMIT 20").fetchall()
    c.close()
    return {"total_messages":total,"unique_users":users,"avg_sentiment":round(float(avg),3),
            "top_intents":[{"intent":r["intent"],"count":r["cnt"]} for r in intents],
            "platform_breakdown":{r["platform"]:r["cnt"] for r in plats},
            "response_effectiveness":round(float(eff),3),
            "recent":[{"user_message":r["user_message"],"bot_reply":r["bot_reply"],
                       "intent":r["intent"],"sentiment":r["sentiment"],"emotion":r["emotion"]} for r in recent]}

# ---------- responses ----------
_oai = None
def _get_oai():
    global _oai
    if _oai is None:
        if not USE_GPT or not OPENAI_API_KEY:
            _oai = False
            return _oai
        try:
            from openai import OpenAI
            _oai = OpenAI(api_key=OPENAI_API_KEY)
        except Exception:
            # fallback for old openai SDK
            try:
                import openai as _o
                _o.api_key = OPENAI_API_KEY
                _oai = _o
            except Exception:
                _oai = False
    return _oai

def _faq(text):
    low = text.lower().strip()
    # remove common prefixes
    for prefix in ["i want to know about", "i want to know", "tell me about", "tell me",
                   "what is", "what are", "explain", "define", "about", "info on", "information about"]:
        if low.startswith(prefix):
            low = low[len(prefix):].strip()
    # try exact-ish match
    for q, a in FAQ.items():
        if q in low or low in q or low == q.replace("what is ", ""):
            return a
    # original text fallback
    low2 = text.lower().strip()
    for q, a in FAQ.items():
        if q in low2 or low2 in q:
            return a
    return ""

def _prefix(sentiment, emotion):
    if sentiment=="negative": return "I'm sorry you're feeling this way. "
    if emotion=="anger": return "I understand this can be frustrating. "
    if sentiment=="positive": return "Great! "
    return ""

def _gpt(msg, ctx, sentiment, emotion):
    client = _get_oai()
    if not client: return ""
    try:
        msgs = [{"role":"system","content":f"You are a helpful, concise AI assistant. Sentiment:{sentiment}, emotion:{emotion}. Keep replies under 120 words."}]
        for t in ctx[-6:]: msgs.append({"role":t["role"],"content":t["content"]})
        msgs.append({"role":"user","content":msg})
        # new SDK
        if hasattr(client, "chat"):
            resp = client.chat.completions.create(model=OPENAI_MODEL, messages=msgs, max_tokens=200, temperature=0.7)
            return resp.choices[0].message.content.strip()
        # old SDK fallback
        import openai as _o
        resp = _o.ChatCompletion.create(model=OPENAI_MODEL, messages=msgs, max_tokens=200, temperature=0.7)
        return resp["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return ""

def generate_response(user_message, context, sentiment, emotion):
    entities = extract_entities(user_message)
    # force ChatGPT if user prefixes with "gpt:" or "ask gpt"
    low = user_message.lower().strip()
    if low.startswith("gpt:") or low.startswith("ask gpt ") or low.startswith("chatgpt "):
        q = user_message.split(":", 1)[-1] if ":" in user_message else user_message
        gpt = _gpt(q.strip(), context, sentiment, emotion)
        if gpt:
            return gpt, "gpt", 0.9, entities
        return ("ChatGPT is not configured. Add a valid OpenAI API key (sk-...) in .env "
                "and restart the server.", "gpt_unavailable", 0.0, entities)
    intent, conf = predict_intent(user_message)
    # FAQ first
    faq_ans = _faq(user_message)
    if faq_ans:
        reply = _prefix(sentiment, emotion) + faq_ans
        return reply, "faq", 0.95, entities
    if intent in INTENT_RESPONSES and intent != "unknown":
        base = INTENT_RESPONSES[intent]
        if emotion in ("anger","sadness") and intent in ("complaint","refund"):
            base = "I sincerely apologize. " + base
        reply = _prefix(sentiment, emotion) + base
        if conf < 0.6:
            gpt = _gpt(user_message, context, sentiment, emotion)
            if gpt: reply = gpt
        # self-learning adjustment
        q = get_q(f"intent:{intent}")
        if q < -0.3:
            reply = "Let me try a different approach. " + reply
        return reply, intent, conf, entities
    gpt = _gpt(user_message, context, sentiment, emotion)
    if gpt:
        return gpt, "gpt", 0.7, entities
    fallback = ("I don't have a specific answer for that yet, but I'm learning! "
                "Try asking about AI, machine learning, NLP, FastAPI, or common tasks like refunds, tracking, and bookings.")
    return _prefix(sentiment, emotion) + fallback, "fallback", 0.3, entities

def _format(reply, platform):
    if platform == "whatsapp": return reply + "\n\n_Reply to continue_"
    if platform == "slack": return f"*{reply}*"
    if platform == "voice": return reply.replace("*","").replace("_","")
    return reply

# ---------- schemas ----------
class ChatRequest(BaseModel):
    user_id: str
    message: str
    platform: str = "web"
    session_id: Optional[str] = None
class ChatResponse(BaseModel):
    session_id: str; reply: str; intent: str; entities: Dict[str, List[str]]
    sentiment: str; sentiment_score: float; emotion: str; confidence: float
    platform: str; timestamp: str
class FeedbackRequest(BaseModel):
    session_id: str; message_id: Optional[int] = None
    rating: int = Field(..., ge=1, le=5); comment: Optional[str] = None

# ---------- app ----------
app = FastAPI(title="Dynamic AI Chatbot", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

@app.get("/", response_class=HTMLResponse)
def home():
    try:
        with open(os.path.join(os.path.dirname(__file__), "index.html"), encoding="utf-8") as f:
            return f.read()
    except Exception:
        return "<h1>Dynamic AI Chatbot</h1><p>Use POST /chat. See /docs</p>"

@app.get("/health")
def health(): return {"status":"ok","app":"Dynamic AI Chatbot"}

@app.get("/chat")
def chat_info():
    return {"message": "Use POST /chat with JSON: {user_id, message, platform, session_id}", "docs": "/docs"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    sid = req.session_id or str(uuid.uuid4())
    ctx = memory.get(sid)
    sentiment, score = analyze_sentiment(req.message)
    emotion = detect_emotion(req.message)
    reply, intent, conf, entities = generate_response(req.message, ctx, sentiment, emotion)
    memory.add(sid, "user", req.message)
    memory.add(sid, "assistant", reply)
    mid = log_interaction(sid, req.user_id, req.platform, req.message, reply,
                          intent, sentiment, score, emotion, conf)
    return ChatResponse(session_id=sid, reply=_format(reply, req.platform), intent=intent,
        entities=entities, sentiment=sentiment, sentiment_score=score, emotion=emotion,
        confidence=round(conf,3), platform=req.platform, timestamp=datetime.utcnow().isoformat())

@app.post("/feedback")
def feedback(req: FeedbackRequest):
    log_feedback(req.session_id, req.message_id, req.rating, req.comment)
    return {"status":"recorded","thanks":"Feedback saved. The bot will learn from it."}

@app.get("/analytics")
def analytics(): return get_analytics()

@app.get("/history/{sid}")
def history(sid): return {"session_id":sid,"messages":memory.get(sid)}

@app.delete("/session/{sid}")
def reset(sid): memory.clear(sid); return {"status":"cleared"}

@app.websocket("/ws/{sid}")
async def ws_chat(ws: WebSocket, sid: str):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_text()
            req = ChatRequest(user_id="ws_user", message=data, platform="web", session_id=sid)
            r = chat(req)
            await ws.send_json(r.dict())
    except WebSocketDisconnect:
        pass

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    s = get_analytics()
    rows = s["recent"]
    pos = sum(1 for r in rows if r["sentiment"] == "positive")
    neu = sum(1 for r in rows if r["sentiment"] == "neutral")
    neg = sum(1 for r in rows if r["sentiment"] == "negative")

    # Build HTML with .replace() to avoid f-string brace conflicts with CSS/JS
    tmpl = """
<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smart Analytics Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Tahoma,sans-serif;background:#f4f6f8;color:#333;padding:20px}
.container{max-width:1200px;margin:0 auto}
.header{background:linear-gradient(135deg,#1e3a8a,#3b82f6);color:#fff;padding:24px 32px;border-radius:12px;margin-bottom:24px;box-shadow:0 4px 12px rgba(0,0,0,0.1)}
.header h1{font-size:26px;margin-bottom:8px}
.header .subtitle{opacity:0.9;font-size:14px}
.stats-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin-bottom:24px}
.stat-card{background:#fff;padding:20px;border-radius:10px;box-shadow:0 2px 8px rgba(0,0,0,0.08);text-align:center}
.stat-card .value{font-size:30px;font-weight:bold;margin:8px 0;color:#1e3a8a}
.stat-card .label{font-size:14px;color:#666}
.stat-card .change{font-size:12px;color:#10b981;font-weight:600;margin-top:4px}
.charts-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px;margin-bottom:24px}
.chart-card{background:#fff;padding:20px;border-radius:10px;box-shadow:0 2px 8px rgba(0,0,0,0.08)}
.chart-card h3{margin-bottom:16px;font-size:18px;color:#1e3a8a}
.table-card{background:#fff;padding:20px;border-radius:10px;box-shadow:0 2px 8px rgba(0,0,0,0.08)}
.table-card h3{margin-bottom:16px;font-size:18px;color:#1e3a8a}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{border-bottom:1px solid #e5e7eb;padding:10px;text-align:left}
th{background:#f9fafb;font-weight:600;color:#374151;position:sticky;top:0}
tr:hover{background:#f3f4f6}
.sent-badge{display:inline-block;padding:4px 8px;border-radius:12px;font-size:11px;font-weight:600;color:#fff}
.sent-positive{background:#10b981}.sent-neutral{background:#6b7280}.sent-negative{background:#ef4444}
.filters{margin-bottom:16px;display:flex;gap:8px;flex-wrap:wrap}
.filter-btn{padding:6px 14px;border:1px solid #d1d5db;background:#fff;border-radius:6px;cursor:pointer;font-size:13px}
.filter-btn.active{background:#1e3a8a;color:#fff;border-color:#1e3a8a}
.empty{text-align:center;color:#666;padding:24px}
.refresh-btn{margin-bottom:16px;padding:8px 16px;background:#1e3a8a;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:14px}
.refresh-btn:hover{background:#1d4ed8}
@media(max-width:768px){body{padding:10px}.stats-grid{grid-template-columns:1fr}}
</style>
</head><body>
<div class="container">
  <div class="header">
    <h1>📊 Smart Analytics Dashboard</h1>
    <div class="subtitle">Real-time chatbot performance & user interaction insights</div>
  </div>

  <div class="stats-grid">
    <div class="stat-card"><div class="label">Total Messages</div><div class="value">TOTAL_MSGS</div><div class="change">▲ conversations tracked</div></div>
    <div class="stat-card"><div class="label">Unique Users</div><div class="value">UNIQUE_USERS</div><div class="change">▲ active users</div></div>
    <div class="stat-card"><div class="label">Avg Sentiment</div><div class="value">AVG_SENT</div><div class="change">▲ score (-1 to +1)</div></div>
    <div class="stat-card"><div class="label">Response Effectiveness</div><div class="value">EFFECTIVENESS</div><div class="change">▲ from user feedback</div></div>
  </div>

  <button class="refresh-btn" onclick="location.reload()">🔄 Refresh Data</button>

  <div class="charts-grid">
    <div class="chart-card">
      <h3>Sentiment Distribution</h3>
      <canvas id="sentimentChart"></canvas>
    </div>
    <div class="chart-card">
      <h3>Top Intents</h3>
      <canvas id="intentChart"></canvas>
    </div>
    <div class="chart-card" style="grid-column: span 2;">
      <h3>Platform Breakdown</h3>
      <canvas id="platformChart"></canvas>
    </div>
  </div>

  <div class="table-card">
    <div class="filters">
      <button class="filter-btn active" onclick="filterRows('all')">All</button>
      <button class="filter-btn" onclick="filterRows('positive')">Positive</button>
      <button class="filter-btn" onclick="filterRows('neutral')">Neutral</button>
      <button class="filter-btn" onclick="filterRows('negative')">Negative</button>
    </div>
    <h3>Recent Interactions</h3>
    <table id="historyTable">
      <thead><tr><th>User Message</th><th>Bot Reply</th><th>Intent</th><th>Sentiment</th><th>Emotion</th></tr></thead>
      <tbody id="tableBody">
        ROWS_HTML
      </tbody>
    </table>
    EMPTY_MSG
  </div>
</div>

<script>
// Inject data from Python
window.__chatData = {
  sentiment: {pos: POS, neu: NEU, neg: NEG},
  intents: INTENTS_JSON,
  platforms: PLATFORMS_JSON
};

// Sentiment Pie Chart
new Chart(document.getElementById('sentimentChart').getContext('2d'), {
  type: 'doughnut',
  data: {
    labels: ['Positive','Neutral','Negative'],
    datasets: [{
      data: [window.__chatData.sentiment.pos, window.__chatData.sentiment.neu, window.__chatData.sentiment.neg],
      backgroundColor: ['#10b981','#6b7280','#ef4444'],
      borderWidth: 2,
      borderColor: '#fff'
    }]
  },
  options: { responsive: true, plugins: { legend: { position: 'bottom' }, title: { display: true, text: 'Sentiment Analysis' } } }
});

// Intents Bar Chart
new Chart(document.getElementById('intentChart').getContext('2d'), {
  type: 'bar',
  data: {
    labels: window.__chatData.intents.map(i => i.intent),
    datasets: [{
      label: 'Messages',
      data: window.__chatData.intents.map(i => i.count),
      backgroundColor: '#3b82f6',
      borderRadius: 4
    }]
  },
  options: { responsive: true, plugins: { legend: { display: false }, title: { display: true, text: 'Top Intents' } }, scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } } }
});

// Platform Pie Chart
new Chart(document.getElementById('platformChart').getContext('2d'), {
  type: 'pie',
  data: {
    labels: Object.keys(window.__chatData.platforms),
    datasets: [{
      data: Object.values(window.__chatData.platforms),
      backgroundColor: ['#3b82f6','#10b981','#f59e0b','#ef4444','#8b5cf6'],
      borderWidth: 2,
      borderColor: '#fff'
    }]
  },
  options: { responsive: true, plugins: { legend: { position: 'bottom' }, title: { display: true, text: 'Platform Breakdown' } } }
});

// Filter table rows
function filterRows(sent){
  const rows = document.querySelectorAll('#tableBody tr');
  const btns = document.querySelectorAll('.filter-btn');
  btns.forEach(b=>b.classList.remove('active'));
  event.target.classList.add('active');
  rows.forEach(r=>{
    r.style.display = (sent==='all' || r.dataset.sent===sent) ? '' : 'none';
  });
}
</script>
</body></html>
"""

    import json as _json
    rows_html = "".join(
        f"<tr data-sent='{r['sentiment']}'><td>{r['user_message']}</td><td>{r['bot_reply']}</td><td>{r['intent']}</td>"
        f"<td><span class='sent-badge sent-{r['sentiment']}'>{r['sentiment']}</span></td>"
        f"<td>{r.get('emotion','neutral')}</td></tr>" for r in rows
    ) or ""
    empty_msg = '<p class="empty">No interactions yet. Start chatting to see data here.</p>' if not rows else ""

    html = (tmpl
        .replace("TOTAL_MSGS", str(s["total_messages"]))
        .replace("UNIQUE_USERS", str(s["unique_users"]))
        .replace("AVG_SENT", str(s["avg_sentiment"]))
        .replace("EFFECTIVENESS", str(int(s["response_effectiveness"]*100)) + "%")
        .replace("ROWS_HTML", rows_html)
        .replace("EMPTY_MSG", empty_msg)
        .replace("POS", str(pos))
        .replace("NEU", str(neu))
        .replace("NEG", str(neg))
        .replace("INTENTS_JSON", _json.dumps(s["top_intents"]))
        .replace("PLATFORMS_JSON", _json.dumps(s["platform_breakdown"]))
    )
    return html

# ---------- Telegram webhook ----------
@app.post("/telegram/webhook")
def telegram_webhook(update: dict):
    msg = update.get("message", {})
    chat_id = msg.get("chat", {}).get("id")
    text = msg.get("text", "")
    if not chat_id or not text:
        return {"ok": True}
    sid = f"tg_{chat_id}"
    req = ChatRequest(user_id=f"tg_{chat_id}", message=text, platform="telegram", session_id=sid)
    r = chat(req)
    if TELEGRAM_BOT_TOKEN:
        try:
            data = json.dumps({"chat_id": chat_id, "text": r.reply}).encode()
            urllib.request.urlopen(
                urllib.request.Request(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                    data=data, headers={"Content-Type": "application/json"}))
        except Exception:
            pass
    return {"ok": True}

if __name__ == "__main__":
    uvicorn.run("chatbot:app", host="0.0.0.0", port=8000, reload=True)
