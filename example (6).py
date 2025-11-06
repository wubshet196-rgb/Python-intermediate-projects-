from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import sqlite3, os, datetime, random, joblib
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = FastAPI(title="SmartTalk AI Chatbot")

DB_PATH = "chat_memory.db"
MODEL_PATH = "intent_model.joblib"
VECT_PATH = "vectorizer.joblib"

nlp = spacy.load("en_core_web_sm")

# Sample training data
training_data = [
    {"text": "hello", "intent": "greeting"},
    {"text": "hi", "intent": "greeting"},
    {"text": "how are you", "intent": "ask_health"},
    {"text": "what's up", "intent": "ask_health"},
    {"text": "bye", "intent": "goodbye"},
    {"text": "goodbye", "intent": "goodbye"},
    {"text": "thank you", "intent": "thanks"},
    {"text": "tell me a joke", "intent": "joke"},
    {"text": "say a joke", "intent": "joke"},
    {"text": "what's the weather like", "intent": "weather"},
]

responses = {
    "greeting": ["Hey there!", "Hello!", "Hi! How can I help?"],
    "ask_health": ["I'm great! How about you?", "Doing awesome, thanks!"],
    "goodbye": ["Bye!", "See you later!", "Goodbye!"],
    "thanks": ["You're welcome!", "No problem!"],
    "joke": [
        "Why did the programmer quit his job? Because he didn’t get arrays!",
        "Why do Java developers wear glasses? Because they don’t C#!",
    ],
    "weather": ["I'm not sure, but it looks like a nice day!"],
    "unknown": ["Sorry, I didn’t get that.", "Can you say that again?"],
}

# Database setup
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """CREATE TABLE IF NOT EXISTS chat
             (id INTEGER PRIMARY KEY AUTOINCREMENT,
              user TEXT,
              role TEXT,
              text TEXT,
              time TEXT)"""
    )
    conn.commit()
    conn.close()

def save_message(user, role, text):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO chat (user, role, text, time) VALUES (?, ?, ?, ?)",
        (user, role, text, datetime.datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()

def preprocess(text):
    doc = nlp(text.lower())
    tokens = [t.lemma_ for t in doc if not (t.is_stop or t.is_punct)]
    return " ".join(tokens)

def train_model():
    texts = [preprocess(d["text"]) for d in training_data]
    intents = [d["intent"] for d in training_data]
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    model = LogisticRegression()
    model.fit(X, intents)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECT_PATH)
    return model, vectorizer

def load_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(VECT_PATH):
        return joblib.load(MODEL_PATH), joblib.load(VECT_PATH)
    else:
        return train_model()

model, vectorizer = load_model()

def predict_intent(text):
    processed = preprocess(text)
    X = vectorizer.transform([processed])
    intent = model.predict(X)[0]
    prob = model.predict_proba(X).max()
    if prob < 0.5:
        return "unknown"
    return intent

def get_response(intent):
    return random.choice(responses.get(intent, responses["unknown"]))

class Message(BaseModel):
    user: str
    text: str

@app.on_event("startup")
def startup():
    init_db()

@app.post("/chat")
def chat(msg: Message):
    intent = predict_intent(msg.text)
    bot_reply = get_response(intent)
    save_message(msg.user, "user", msg.text)
    save_message(msg.user, "bot", bot_reply)
    return {"user": msg.text, "intent": intent, "reply": bot_reply}

@app.get("/history/{user}")
def history(user: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, text, time FROM chat WHERE user=? ORDER BY id ASC", (user,))
    data = c.fetchall()
    conn.close()
    return [{"role": r, "text": t, "time": time} for r, t, time in data]

@app.get("/")
def home():
    return {"message": "SmartTalk AI Chatbot is running!"}

# Run with: uvicorn chatbot:app --reload
