# app.py — Chatsy:AI Assistant (minimal UI)
# Run:     streamlit run app.py
# Setup:   python ingest.py  ← run once first

import json
import math
import pickle
import re
from collections import Counter
from datetime import datetime

import pandas as pd
import streamlit as st
import os
import requests

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chatsy:AI Assistant",
    page_icon="💊",
    layout="centered",
)

# ─────────────────────────────────────────────────────────────
#  STYLES
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f7f4f0; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 0 !important; max-width: 760px !important; }

/* ── Header ──────────────────────────────────────── */
.chatsy-header {
    background: linear-gradient(135deg, #cc0000, #8b0000);
    padding: 14px 24px;
    display: flex; align-items: center; gap: 13px;
    border-radius: 0 0 16px 16px;
    box-shadow: 0 4px 20px rgba(180,0,0,0.25);
    margin-bottom: 24px;
}
.chatsy-icon {
    background: rgba(255,255,255,0.18); border-radius: 10px;
    padding: 8px 11px; font-size: 20px; line-height: 1;
}
.chatsy-name {
    font-family: 'Playfair Display', serif;
    color: #fff; font-size: 20px; margin: 0; line-height: 1;
}
.chatsy-sub { color: rgba(255,255,255,0.6); font-size: 11px; margin-top: 3px; }

/* ── Messages ────────────────────────────────────── */
.msg-user {
    display: flex; justify-content: flex-end;
    margin-bottom: 12px; animation: pop .2s ease;
}
.msg-bot {
    display: flex; align-items: flex-end; gap: 8px;
    margin-bottom: 12px; animation: pop .2s ease;
}
.bot-ava {
    width: 30px; height: 30px; border-radius: 50%; flex-shrink: 0;
    background: linear-gradient(135deg,#cc0000,#8b0000);
    display: flex; align-items: center; justify-content: center; font-size: 13px;
}
.bubble-user {
    background: linear-gradient(135deg,#cc0000,#8b0000);
    color: #fff; border-radius: 16px 16px 4px 16px;
    padding: 10px 15px; max-width: 78%;
    font-size: 14px; line-height: 1.6;
}
.bubble-bot {
    background: #fff; color: #1a1a1a;
    border-radius: 16px 16px 16px 4px;
    padding: 11px 15px; max-width: 78%;
    font-size: 14px; line-height: 1.6;
    border: 1px solid #e5dfd8;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.bubble-emrg {
    background: #fff5f5; border: 1.5px solid #fca5a5; color: #991b1b;
    border-radius: 16px 16px 16px 4px;
    padding: 11px 15px; max-width: 78%;
    font-size: 14px; line-height: 1.6;
}
.msg-time { font-size: 9px; color: rgba(255,255,255,0.4); margin-top: 4px; text-align: right; }
.msg-time-bot { font-size: 9px; color: #c0b8b0; margin-top: 4px; }

@keyframes pop {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────
INDEX_PATH = "data/search_index.pkl"
# Mistral API model — free tier at console.mistral.ai
MISTRAL_MODEL = "open-mixtral-8x7b"

EMERGENCY_KEYWORDS = [
    "overdose","took too many","swallowed poison","can't breathe",
    "chest pain","severe allergic","anaphylaxis","suicid","self-harm","kill myself",
]

# ─────────────────────────────────────────────────────────────
#  LOAD INDEX
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_index():
    try:
        with open(INDEX_PATH, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

# ─────────────────────────────────────────────────────────────
#  PANDAS TF-IDF SEARCH
# ─────────────────────────────────────────────────────────────
def tokenize(text: str) -> list[str]:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [t for t in text.split() if len(t) > 1]


def search(query: str, top_k: int = 6) -> list[tuple[dict, float]]:
    idx = load_index()
    if idx is None:
        return _keyword_fallback(query, top_k)

    df, idf, matrix = idx["df"], idx["idf"], idx["matrix"]
    tokens = tokenize(query)
    if not tokens:
        return []

    tf        = Counter(tokens)
    total     = len(tokens)
    query_vec = pd.Series(
        {term: (tf.get(term, 0) / total) * idf.get(term, 0.0) for term in matrix.columns}
    )
    dot    = matrix.mul(query_vec, axis=1).sum(axis=1)
    q_mag  = math.sqrt((query_vec ** 2).sum()) or 1e-10
    d_mags = matrix.pow(2).sum(axis=1).pow(0.5).replace(0, 1e-10)
    scores = dot / (q_mag * d_mags)

    results = []
    for pid, score in scores.nlargest(top_k).items():
        p = df.loc[pid].to_dict()
        p["id"] = pid
        results.append((p, float(score)))
    return results


def _keyword_fallback(query: str, top_k: int) -> list[tuple[dict, float]]:
    try:
        records = []
        with open("data/catalog.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        df    = pd.DataFrame(records)
        words = set(tokenize(query))
        def score_row(row):
            s = f"{row['name']} {row['brand']} {row['category']} {' '.join(row.get('tags',[]))}"
            return sum(1 for w in words if w in s.lower())
        df["score"] = df.apply(score_row, axis=1)
        df = df[df["score"] > 0].nlargest(top_k, "score")
        return [(r.to_dict(), r["score"]) for _, r in df.iterrows()]
    except Exception:
        return []


def build_rag_context(results: list[tuple[dict, float]]) -> str:
    if not results:
        return ""
    lines = ["RELEVANT PRODUCTS (use only these to answer):"]
    for p, score in results:
        tags = ", ".join(p.get("tags", [])[:5])
        lines.append(
            f"\n• {p['name']}\n"
            f"  Brand: {p['brand']}  |  Category: {p['category']}  |  Price: ${p['price']:.2f}\n"
            f"  {p['description']}\n"
            f"  Keywords: {tags}"
        )
    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "messages":     [],   # Mistral API history
        "display_msgs": [],   # UI bubbles
        "summary":      None, # Layer 2
        "facts":        [],   # Layer 3
        "ctx": {"price": None, "categories": [], "concerns": []},
        "msg_count":    0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

# ─────────────────────────────────────────────────────────────
#  CONTEXT EXTRACTION
# ─────────────────────────────────────────────────────────────
def extract_context(text: str):
    t   = text.lower()
    ctx = st.session_state.ctx
    m   = re.search(r'under \$?(\d+)|less than \$?(\d+)|\$(\d+) or less|budget.*\$?(\d+)', t)
    if m:
        ctx["price"] = f"under ${next(v for v in m.groups() if v)}"

    cat_kws = {
        "Allergy":         ["allergy","sneezing","runny nose","antihistamine"],
        "Pain Relief":     ["pain","headache","backache","ibuprofen","tylenol"],
        "Cold & Flu":      ["cold","flu","cough","congestion","fever"],
        "Vitamins":        ["vitamin","supplement","multivitamin","probiotic"],
        "Skincare":        ["skin","moisturizer","sunscreen","acne","lotion"],
        "Baby Care":       ["baby","infant","diaper","formula","newborn"],
        "Digestive":       ["stomach","heartburn","constipation","diarrhea","gas"],
        "First Aid":       ["wound","cut","bandage","antiseptic","burn"],
        "Personal Care":   ["toothpaste","shampoo","deodorant","razor"],
        "Sleep & Wellness":["sleep","insomnia","melatonin","snoring"],
        "Eye Care":        ["eye","dry eyes","contact","redness"],
    }
    for cat, kws in cat_kws.items():
        if any(k in t for k in kws) and cat not in ctx["categories"]:
            ctx["categories"].append(cat)

    for kw in ["diabetes","pregnant","nursing","gluten","lactose","vegan",
               "high blood pressure","eczema","sensitive skin"]:
        if kw in t and kw not in ctx["concerns"]:
            ctx["concerns"].append(kw)

# ─────────────────────────────────────────────────────────────
#  MEMORY
# ─────────────────────────────────────────────────────────────
def build_memory_block() -> str:
    parts = []
    if st.session_state.summary:
        parts.append(f"CONVERSATION SUMMARY:\n{st.session_state.summary}")
    ctx   = st.session_state.ctx
    lines = []
    if ctx["price"]:       lines.append(f"Budget: {ctx['price']}")
    if ctx["categories"]:  lines.append(f"Interests: {', '.join(ctx['categories'])}")
    if ctx["concerns"]:    lines.append(f"Health concerns: {', '.join(ctx['concerns'])}")
    if lines:
        parts.append("SESSION CONTEXT:\n" + "\n".join(f"  • {l}" for l in lines))
    if st.session_state.facts:
        parts.append("LEARNED FACTS:\n" + "\n".join(f"  • {f}" for f in st.session_state.facts))
    if not parts:
        return ""
    sep = "─" * 44
    return f"\n{sep}\nMEMORY:\n{sep}\n" + "\n\n".join(parts) + f"\n{sep}\n"

# ─────────────────────────────────────────────────────────────
#  MISTRAL CLIENT
# ─────────────────────────────────────────────────────────────
def get_token() -> str | None:
    # Try st.secrets first, then env var
    names = ["MISTRAL_API_KEY", "mistral_api_key"]
    for n in names:
        try:
            v = st.secrets.get(n)
            if v and str(v) not in ("", "your_key_here"):
                return str(v)
        except Exception:
            pass
        v = os.environ.get(n, "")
        if v:
            return v
    return None


def get_api_key():
    key = get_token()
    if not key:
        key = st.session_state.get("manual_token", "")
    return key or None

def _call_mistral(messages: list[dict], max_tokens: int = 1024) -> str:
    api_key = get_api_key()
    if not api_key:
        raise ValueError("No Mistral API key configured.")
    resp = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": MISTRAL_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.95,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()

def is_emergency(text: str) -> bool:
    return any(k in text.lower() for k in EMERGENCY_KEYWORDS)

# ─────────────────────────────────────────────────────────────
#  CHAT
# ─────────────────────────────────────────────────────────────
def chat(user_msg: str) -> str:
    if is_emergency(user_msg):
        return (
            "🚨 Please call **911** immediately or "
            "**Poison Control at 1-800-222-1222** for medication emergencies. "
            "Do not wait."
        )

    extract_context(user_msg)

    results = search(user_msg, top_k=6)
    rag_ctx = build_rag_context(results)

    if len(st.session_state.messages) > 14:
        _summarise()

    system = f"""You are Chatsy, a friendly AI shopping assistant.
Recommend products from the catalog below with name, price, and a clear reason.
Be concise — 2 to 4 short paragraphs. List products as: **Name** — $Price — Why it's great.
Only recommend products from the context below. Never diagnose or prescribe.

{rag_ctx}
{build_memory_block()}"""

    messages = [{"role": "system", "content": system}]
    messages += st.session_state.messages[-20:]
    messages.append({"role": "user", "content": user_msg})

    reply = _call_mistral(messages)

    st.session_state.messages.append({"role": "user",      "content": user_msg})
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.msg_count += 1

    _extract_facts(user_msg, reply)
    return reply


def _summarise():
    old   = st.session_state.messages[:-8]
    if not old:
        return
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in old)
    prev  = st.session_state.summary or ""
    try:
        summary = _call_mistral([
            {"role": "system",  "content": "You summarise conversations concisely. Output only the summary."},
            {"role": "user",    "content": (
                f"{'Existing summary: ' + prev + chr(10) if prev else ''}"
                f"Conversation:\n{convo}\n\n"
                "Summarise in max 100 words: what the customer needed, products discussed, preferences."
            )},
        ], max_tokens=180)
        st.session_state.summary  = summary
        st.session_state.messages = st.session_state.messages[-8:]
    except Exception:
        pass


def _extract_facts(user_msg: str, reply: str):
    try:
        raw = _call_mistral([
            {"role": "system",  "content": "Extract facts and return ONLY a valid JSON array. No markdown."},
            {"role": "user",    "content": (
                f'USER: "{user_msg}"\nASSISTANT: "{reply[:200]}"\n\n'
                "Extract NEW learnable facts about this customer (budget, preferences, health concerns, allergies). "
                "Return ONLY a JSON array of short strings. If none, return []."
            )},
        ], max_tokens=100)
        raw   = raw.strip().replace("```json","").replace("```","").strip()
        facts = json.loads(raw)
        if isinstance(facts, list):
            for f in facts:
                if isinstance(f, str) and len(f) > 5 and f not in st.session_state.facts:
                    st.session_state.facts.append(f)
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────
#  UI
# ─────────────────────────────────────────────────────────────
def render_header():
    st.markdown("""
    <div class="chatsy-header">
      <div class="chatsy-icon">🐢</div>
      <div>
        <p class="chatsy-name">Chatsy</p>
        <p class="chatsy-sub">AI Shopping Assistant</p>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_message(msg: dict):
    t = msg.get("time", "")
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="msg-user">
          <div class="bubble-user">{msg['content']}<div class="msg-time">{t}</div></div>
        </div>""", unsafe_allow_html=True)
    else:
        em  = msg.get("emergency", False)
        cls = "bubble-emrg" if em else "bubble-bot"
        ava = "🚨" if em else "🐢"
        st.markdown(f"""
        <div class="msg-bot">
          <div class="bot-ava">{ava}</div>
          <div class="{cls}">{msg['content']}<div class="msg-time-bot">{t}</div></div>
        </div>""", unsafe_allow_html=True)


def _send(text: str):
    if not text.strip():
        return
    st.session_state.display_msgs.append({
        "role": "user", "content": text,
        "time": datetime.now().strftime("%I:%M %p"),
    })
    with st.spinner("Chatsy is thinking..."):
        reply = chat(text)
    st.session_state.display_msgs.append({
        "role": "assistant", "content": reply,
        "time": datetime.now().strftime("%I:%M %p"),
        "emergency": is_emergency(text),
    })
    st.rerun()

# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def render_token_gate():
    """Shown when no token is found anywhere — lets user paste it directly."""
    st.markdown("""
    <div style="max-width:480px;margin:60px auto;background:#fff;border-radius:16px;
         padding:32px;border:1px solid #e5dfd8;box-shadow:0 2px 12px rgba(0,0,0,0.06)">
      <div style="font-size:32px;text-align:center;margin-bottom:12px">🔑</div>
      <div style="font-family:'Playfair Display',serif;font-size:20px;font-weight:700;
           text-align:center;margin-bottom:8px">HuggingFace Token Required</div>
      <div style="color:#666;font-size:13.5px;line-height:1.6;margin-bottom:20px;text-align:center">
        Chatsy needs a Mistral API key to work.<br>
        Get a free one at
        <a href="https://console.mistral.ai/api-keys" target="_blank">
        console.mistral.ai/api-keys</a>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        token_input = st.text_input(
            "Paste your HuggingFace token",
            type="password",
            placeholder="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        )
        if st.button("Save & Start", use_container_width=True):
            if len(token_input) > 10:
                st.session_state.manual_token = token_input
                st.rerun()
            else:
                st.error("Enter a valid Mistral API key")

        st.markdown("""
        <div style="color:#aaa;font-size:11.5px;text-align:center;margin-top:12px">
          Or create <code>.streamlit/secrets.toml</code> with:<br>
          <code>MISTRAL_API_KEY = "your_key"</code>
        </div>
        """, unsafe_allow_html=True)


def main():
    init_state()
    render_header()

    # Show token gate if no token available
    if not get_token() and not st.session_state.get("manual_token"):
        render_token_gate()
        return

    for msg in st.session_state.display_msgs:
        render_message(msg)

    if prompt := st.chat_input("Ask me about any product..."):
        _send(prompt)

if __name__ == "__main__":
    main()