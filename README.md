# 🤖 Dynamic AI Chatbot

A conversational AI chatbot built with **Python** and **FastAPI**. It features NLP-based intent recognition, Named Entity Recognition (NER), contextual memory, sentiment & emotion detection, ChatGPT (OpenAI) integration, self-learning via feedback, Telegram webhook support, and an interactive analytics dashboard — all in a single, minimal file structure.

> Built for a **Data Science Internship** project.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 **NLP Intent Recognition** | TF-IDF + Logistic Regression classifier trained on common user intents |
| 🏷️ **Named Entity Recognition** | Extracts emails, phone numbers, dates, order IDs, amounts, cities |
| 💾 **Contextual Memory** | Maintains per-session conversation history (configurable turn window) |
| 😊 **Sentiment & Emotion Detection** | VADER-based sentiment analysis + keyword emotion detection |
| 🤖 **ChatGPT Integration** | OpenAI GPT responses for complex/unknown queries (configurable via `.env`) |
| ❓ **FAQ & Rule-based Responses** | Pre-trained answers for common questions |
| 📚 **Self-Learning** | Q-value updates from user feedback (1–5 rating) to improve over time |
| 📱 **Multi-Platform** | Web, Telegram (webhook), and extensible to other platforms |
| 📊 **Smart Analytics Dashboard** | Interactive charts (Chart.js), sentiment filters, recent interactions table |
| 🌐 **REST API** | Clean JSON endpoints for chat, feedback, analytics, and session management |

---

## 📁 Project Structure

```
chatbot_simple/
├── chatbot.py        # Main FastAPI application (all-in-one)
├── index.html        # Web chat UI (voice-enabled)
├── .env              # Environment variables (API keys, tokens)
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── chatbot.db        # SQLite database (auto-created)
```

---

## 🚀 Quick Start

### 1. Clone / Download
```bash
cd C:\Users\lenovo
mkdir chatbot_simple
cd chatbot_simple
```
Place `chatbot.py`, `index.html`, `requirements.txt`, and `.env` in this folder.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment (`.env`)
Create a `.env` file:
```env
OPENAI_API_KEY=sk-your-real-openai-key-here
OPENAI_MODEL=gpt-3.5-turbo
USE_GPT=true
TELEGRAM_BOT_TOKEN=your-telegram-bot-token
```
> If you don't have a valid OpenAI key, set `USE_GPT=false`. The bot will use rule-based + FAQ responses instead.

### 4. Run the Server
```bash
python -m uvicorn chatbot:app --reload --port 8000
```

### 5. Open in Browser
- **Chat UI**: http://127.0.0.1:8000/
- **Analytics Dashboard**: http://127.0.0.1:8000/dashboard
- **API Docs**: http://127.0.0.1:8000/docs

---

## 📱 Mobile Usage

Since the server runs on `0.0.0.0`, you can access it from your phone on the same WiFi:

1. Find your PC IP: `ipconfig` (Windows) → IPv4 Address (e.g. `192.168.1.5`)
2. Open phone browser: `http://192.168.1.5:8000/`
3. Or deploy online (Render/Railway/AWS) and access from anywhere.

---

## 🔌 API Endpoints

### `POST /chat`
Send a message and get a bot response.

**Request:**
```json
{
  "user_id": "user_123",
  "message": "hello",
  "platform": "web",
  "session_id": "optional_session_id"
}
```

**Response:**
```json
{
  "session_id": "uuid",
  "reply": "Hello! How can I assist you today?",
  "intent": "greeting",
  "entities": {},
  "sentiment": "positive",
  "sentiment_score": 0.5,
  "emotion": "joy",
  "confidence": 0.95,
  "platform": "web",
  "timestamp": "2026-12-03T..."
}
```

### `POST /feedback`
Submit user rating to improve the bot (self-learning).

```json
{
  "session_id": "uuid",
  "message_id": 1,
  "rating": 5,
  "comment": "Great response!"
}
```

### `GET /analytics`
Get chatbot performance statistics (JSON).

### `GET /dashboard`
Interactive HTML dashboard with Chart.js visualizations.

### `GET /history/{session_id}`
View conversation history for a session.

### `DELETE /session/{session_id}`
Clear conversation memory for a session.

### `WS /ws/{session_id}`
WebSocket endpoint for real-time chat.

### `POST /telegram/webhook`
Telegram bot webhook (set via `setWebhook` with your ngrok/public URL).

---

## 📊 Dashboard Features

- 📈 **Stat Cards**: Total messages, unique users, avg sentiment, response effectiveness
- 🥧 **Sentiment Pie/Doughnut Chart**: Positive / Neutral / Negative distribution
- 📊 **Top Intents Bar Chart**: Most frequent user intents
- 📱 **Platform Breakdown Pie Chart**: Usage by platform
- 🔍 **Sentiment Filters**: Filter the interactions table by sentiment
- 📋 **Recent Interactions Table**: Color-coded sentiment badges with message history

---

## 🧠 How It Works

1. **User sends message** → `/chat` endpoint
2. **Sentiment & Emotion** detected using VADER + keyword matching
3. **Intent predicted** using TF-IDF + Logistic Regression (with keyword fallback)
4. **Response generated** from FAQ, rule-based templates, or ChatGPT (if configured & confidence low)
5. **Interaction logged** to SQLite (`chatbot.db`) for analytics & learning
6. **Feedback ratings** update Q-values so the bot improves over time

---

## 🛠️ Technologies Used

- **Backend**: Python, FastAPI, Uvicorn
- **NLP/ML**: scikit-learn, NLTK (VADER sentiment, tokenization, stopwords)
- **Database**: SQLite
- **Frontend**: HTML, JavaScript, Chart.js (dashboard)
- **Environment**: python-dotenv
- **AI**: OpenAI GPT (optional, via API key)

---

## 📦 Requirements

```text
fastapi
uvicorn[standard]
pydantic
python-dotenv
openai
nltk
scikit-learn
```

Install all:
```bash
pip install -r requirements.txt
```

---

## 🔧 Multi-Platform Setup

### Telegram
1. Create a bot via [@BotFather](https://t.me/botfather) and get the token.
2. Add token to `.env`: `TELEGRAM_BOT_TOKEN=123456:ABC-DEF...`
3. Expose your server publicly (e.g., ngrok: `ngrok http 8000`).
4. Set webhook:
   ```
   https://api.telegram.org/bot<TOKEN>/setWebhook?url=https://your-ngrok-url/telegram/webhook
   ```
5. Message your bot on Telegram.

### WhatsApp
❌ WhatsApp integration was removed from this version to keep the structure minimal.  
You can add it later using Meta Cloud API or Twilio by adding a webhook route similar to `/telegram/webhook`.

---

## 🧪 Testing

```bash
# Health check
curl http://127.0.0.1:8000/health

# Send a message
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"test","message":"hello","platform":"web"}'

# View dashboard
open http://127.0.0.1:8000/dashboard
```

---

## 🎯 Future Enhancements

- Voice input/output (Web Speech API already in `index.html`)
- WhatsApp & Slack webhook integration
- User authentication & session persistence
- Deployment to Render / Railway / AWS
- Multilingual support
- ML model retraining from collected feedback data

---

## 📜 License

MIT License — feel free to use for learning, internships, or production projects.

---

## 👨‍💻 Author

Built for a **Data Science Internship**.  
Feel free to fork, star, and contribute!

---

> 💡 **Tip**: If `index.html` doesn't load, make sure it's in the same folder as `chatbot.py` and the server is started with `--host 0.0.0.0`.