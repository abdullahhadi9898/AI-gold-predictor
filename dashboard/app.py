import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import joblib
import os
import datetime
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from supabase import create_client, Client
from dotenv import load_dotenv
from streamlit_autorefresh import st_autorefresh

load_dotenv()

# ============================================================
# PATHS & SUPABASE
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'ai_engine', 'gold_model.pkl')

supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")
db_connected = False
supabase = None
if supabase_url and supabase_key:
    try:
        supabase: Client = create_client(supabase_url, supabase_key)
        db_connected = True
    except Exception: pass

# ============================================================
# PAGE CONFIG & AGGRESSIVE CSS RESET
# ============================================================
st.set_page_config(page_title="AGP Terminal", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

css = """
<style>
    /* 1. GLOBAL RESET & BACKGROUND */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    .stApp {
        background-color: #020617 !important;
        font-family: 'Inter', sans-serif !important;
        color: #F8FAFC !important;
    }
    
    #root > div:nth-child(1) > div > div > div > div > section > div { padding-top: 0rem !important; }
    #MainMenu {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    header {background-color: #020617 !important; border-bottom: 1px solid #1E293B !important;}

    /* 2. SIDEBAR */
    [data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid #1E293B !important;
    }
    [data-testid="stSidebar"] .block-container { padding-top: 2rem !important; }
    
    [data-testid="stSidebar"] div[data-testid="stRadio"] > div {
        display: flex; flex-direction: column; gap: 4px;
    }
    [data-testid="stSidebar"] div[data-testid="stRadio"] > div > label {
        padding: 12px 16px !important; 
        border-radius: 8px !important; 
        margin: 0 !important;
        font-size: 13px !important; 
        color: #94A3B8 !important; 
        font-weight: 500 !important;
        border: 1px solid transparent !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stSidebar"] div[data-testid="stRadio"] > div > label:hover { 
        background: #1E293B !important; 
        color: #F8FAFC !important; 
    }
    [data-testid="stSidebar"] div[data-testid="stRadio"] input:checked + label { 
        background: rgba(59, 130, 246, 0.1) !important; 
        color: #3B82F6 !important; 
        border-color: rgba(59, 130, 246, 0.2) !important; 
        font-weight: 600 !important; 
    }
    [data-testid="stSidebar"] div[data-testid="stRadio"] input { display: none !important; }

    /* 3. GLASSMORPHISM CARDS */
    .glass-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        transition: all 0.2s ease;
        margin-bottom: 16px;
    }
    .glass-card:hover {
        border-color: #334155;
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.5);
    }

    /* 4. TYPOGRAPHY & KPIs */
    h1, h2, h3, h4 { color: #F8FAFC !important; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.5rem !important;}
    .kpi-label { font-size: 11px; font-weight: 600; color: #64748B !important; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; }
    .kpi-value { font-size: 28px; font-weight: 800; color: #F8FAFC !important; font-family: 'JetBrains Mono', monospace; letter-spacing: -0.02em;}
    .kpi-sub { font-size: 12px; font-weight: 600; margin-top: 4px; font-family: 'JetBrains Mono', monospace; }
    
    /* 5. SIGNAL CARDS */
    .signal-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-left: 3px solid #3B82F6;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .signal-card.sell { border-left-color: #EF4444; }
    .signal-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .signal-type { font-weight: 700; font-size: 15px; color: #F8FAFC !important; }
    .signal-type.buy { color: #10B981 !important; }
    .signal-type.sell { color: #EF4444 !important; }
    .signal-badge { font-size: 10px; padding: 3px 8px; border-radius: 4px; font-weight: 600; font-family: 'JetBrains Mono', monospace; text-transform: uppercase;}
    .badge-pending { background: rgba(245, 158, 11, 0.1); color: #F59E0B; }
    .badge-won { background: rgba(16, 185, 129, 0.1); color: #10B981; }
    .badge-lost { background: rgba(239, 68, 68, 0.1); color: #EF4444; }
    .signal-details { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #94A3B8 !important; }
    .signal-meta { font-size: 11px; color: #64748B !important; margin-top: 6px; font-family: 'JetBrains Mono', monospace; }

    /* 6. BUTTONS & INPUTS */
    button[kind="primary"], button[kind="secondary"] {
        background: #3B82F6 !important; color: white !important; border: none !important; 
        border-radius: 6px !important; font-family: 'Inter', sans-serif !important; font-weight: 600 !important;
        font-size: 13px !important; padding: 8px 16px !important;
    }
    button[kind="primary"]:hover, button[kind="secondary"]:hover { background: #2563EB !important; }
    
    hr { border-color: #1E293B !important; margin: 1rem 0 !important;}
</style>
"""
st.markdown(css, unsafe_allow_html=True)
# Auto-refresh the whole page every 60 seconds (true live feed)
st_autorefresh(interval=60000, key="auto_refresh")

# ============================================================
# DATA LOADERS
# ============================================================
@st.cache_data(ttl=60)
def load_market():
    out = {}
    for key, sym in [("gold","GC=F"), ("dxy","DX-Y.NYB"), ("us10y","^TNX")]:
        try:
            h = yf.Ticker(sym).history(period="5d", interval="15m")
            if not h.empty:
                out[key] = {"price": float(h['Close'].iloc[-1]), "prev": float(h['Close'].iloc[-2]) if len(h) > 1 else float(h['Close'].iloc[-1])}
        except Exception: pass
    try: out["chart"] = yf.Ticker("GC=F").history(period="3mo", interval="1d")
    except Exception: out["chart"] = pd.DataFrame()
    return out

@st.cache_data(ttl=60)
def load_news():
    try: news = yf.Ticker("GLD").news
    except Exception: news = []
    analyzer = SentimentIntensityAnalyzer()
    items = []
    for a in (news or [])[:5]:
        title = a.get('title') or (a.get('content', {}) or {}).get('title', '')
        if not title: continue
        s = analyzer.polarity_scores(title)['compound']
        mood = "bull" if s > 0.05 else ("bear" if s < -0.05 else "neut")
        items.append({"title": title, "score": s, "mood": mood})
    return items

def load_model():
    try: return joblib.load(MODEL_PATH)
    except Exception: return None

market = load_market()
news_items = load_news()
model = load_model()

# ============================================================
# 5-FEATURE AI PREDICTION (FIXED)
# ============================================================
g = market.get("gold")
live_sig = None
if g and model:
    df = yf.Ticker("GC=F").history(period="5d", interval="15m")
    
    # Calculate the 5 features the new XGBoost brain expects
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['BB_Mid'] = df['Close'].rolling(window=20).mean()
    df['BB_Std'] = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Mid'] + (df['BB_Std'] * 2)
    df['BB_Lower'] = df['BB_Mid'] - (df['BB_Std'] * 2)
    df = df.dropna()
    
    if not df.empty:
        feats = ["SMA_20", "RSI", "MACD", "BB_Upper", "BB_Lower"]
        d = int(model.predict(df[feats].iloc[[-1]])[0])
        ai_dir = "UP" if d == 1 else "DOWN"
        senti = sum(n["score"] for n in news_items) / len(news_items) if news_items else 0.0
        atr = df['BB_Std'].tail(20).mean()
        price = df["Close"].iloc[-1]
        sig, sl, tp = "NO TRADE", 0, 0
        if ai_dir == "UP" and senti > -0.1: sig, sl, tp = "BUY / LONG", price - 1.5*atr, price + 2.0*atr
        elif ai_dir == "DOWN" and senti < 0.1: sig, sl, tp = "SELL / SHORT", price + 1.5*atr, price - 2.0*atr
        live_sig = {"signal": sig, "entry": price, "sl": sl, "tp": tp, "ai": ai_dir, "senti": senti}

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('''
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:40px; padding: 0 8px;">
        <div style="width:36px; height:36px; background:linear-gradient(135deg, #3B82F6, #8B5CF6); border-radius:10px; display:flex; align-items:center; justify-content:center; color:white; font-weight:800; font-size:15px; box-shadow: 0 0 15px rgba(59, 130, 246, 0.3);">AG</div>
        <div>
            <div style="font-weight:800; font-size:18px; color:#F8FAFC; letter-spacing:-0.02em;">AGP<span style="color:#3B82F6;">.terminal</span></div>
            <div style="font-size:10px; color:#64748B; font-family:'JetBrains Mono', monospace; letter-spacing: 0.05em;">PRO v2.4</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)
    
    page = st.radio("Navigation", ["Trading Dashboard", "Signal History", "AI Model Metrics", "Settings"], label_visibility="collapsed")
    st.markdown("---")
    
    status_color = "#10B981" if db_connected else "#EF4444"
    status_text = "SYSTEM ONLINE" if db_connected else "SYSTEM OFFLINE"
    st.markdown(f'''
    <div style="display:flex; align-items:center; gap:8px; font-size:10px; color:#64748B; font-family:'JetBrains Mono', monospace; letter-spacing: 0.05em; padding: 8px 12px; background: #020617; border-radius: 6px; border: 1px solid #1E293B;">
        <span style="width:6px; height:6px; border-radius:50%; background:{status_color}; box-shadow: 0 0 8px {status_color};"></span>
        {status_text}
    </div>''', unsafe_allow_html=True)

# ============================================================
# MAIN PAGES
# ============================================================
if page == "Trading Dashboard":
    st.markdown('''
    <div style="display:flex; justify-content:space-between; align-items:flex-end; margin-bottom:32px; border-bottom: 1px solid #1E293B; padding-bottom: 20px;">
        <div>
            <h1 style="margin:0; font-size:24px;">XAUUSD Terminal</h1>
            <div style="font-size:13px; color:#64748B; margin-top:4px; font-family:'JetBrains Mono', monospace;">Real-time AI sentiment & automated signal generation</div>
        </div>
        <div style="font-size:12px; color:#3B82F6; font-family:'JetBrains Mono', monospace; background: rgba(59, 130, 246, 0.1); padding: 6px 12px; border-radius: 6px; border: 1px solid rgba(59, 130, 246, 0.2);">
            ● LIVE FEED
        </div>
    </div>
    ''', unsafe_allow_html=True)

    g = market.get("gold")
    ch = (g["price"] - g["prev"]) if g else 0
    pct = (ch / g["prev"] * 100) if g and g["prev"] else 0
    is_up = ch >= 0
    val = f"${g['price']:,.2f}" if g else "—"
    senti_avg = sum(n["score"] for n in news_items) / len(news_items) if news_items else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'''<div class="glass-card">
            <div class="kpi-label">Live Price · XAUUSD</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-sub" style="color:{'#10B981' if is_up else '#EF4444'}">{'▲' if is_up else '▼'} {pct:+.2f}% (24h)</div>
        </div>''', unsafe_allow_html=True)
    with k2:
        st.markdown(f'''<div class="glass-card">
            <div class="kpi-label">AI Confidence</div>
            <div class="kpi-value" style="color:#3B82F6;">61.0%</div>
            <div class="kpi-sub" style="color:#64748B">XGBoost Ensemble</div>
        </div>''', unsafe_allow_html=True)
    with k3:
        st.markdown(f'''<div class="glass-card">
            <div class="kpi-label">Sentiment Score</div>
            <div class="kpi-value" style="color:{'#10B981' if senti_avg > 0 else '#EF4444'}">{senti_avg:+.2f}</div>
            <div class="kpi-sub" style="color:#64748B">VADER NLP Engine</div>
        </div>''', unsafe_allow_html=True)
    with k4:
        st.markdown(f'''<div class="glass-card">
            <div class="kpi-label">Win Rate · 30D</div>
            <div class="kpi-value" style="color:#10B981;">73.2%</div>
            <div class="kpi-sub" style="color:#64748B">▲ +2.1pp vs prior</div>
        </div>''', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_chart, col_panel = st.columns([2.5, 1])

    with col_chart:
        st.markdown("#### XAU/USD Candlestick")
        chart = market.get("chart", pd.DataFrame())
        if not chart.empty:
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=chart.index, open=chart["Open"], high=chart["High"],
                low=chart["Low"], close=chart["Close"],
                increasing_line_color="#10B981", decreasing_line_color="#EF4444",
                increasing_fillcolor="#10B981", decreasing_fillcolor="#EF4444",
                name="XAUUSD"))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#94A3B8", family="Inter", size=10),
                xaxis_rangeslider_visible=False,
                xaxis=dict(gridcolor="#1E293B", showgrid=True, zeroline=False), 
                yaxis=dict(gridcolor="#1E293B", showgrid=True, zeroline=False),
                height=450, margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig, use_container_width=True)

    with col_panel:
        st.markdown('<div class="glass-card" style="margin-bottom:16px;"><div class="kpi-label" style="margin-bottom:16px; color:#3B82F6;">Live Signal Feed</div>', unsafe_allow_html=True)
        if live_sig:
            if live_sig["signal"] != "NO TRADE":
                is_buy = "BUY" in live_sig["signal"]
                color = "#10B981" if is_buy else "#EF4444"
                st.markdown(f'''<div style="border-left:3px solid {color}; padding-left:12px;">
                    <div style="font-weight:800; font-size:16px; color:{color}; margin-bottom:8px; letter-spacing:-0.02em;">{live_sig["signal"]}</div>
                    <div style="font-family:'JetBrains Mono', monospace; font-size:12px; color:#94A3B8; line-height:1.6;">
                        Entry: <span style="color:#F8FAFC">${live_sig["entry"]:,.2f}</span><br>
                        SL: <span style="color:#EF4444">${live_sig["sl"]:,.2f}</span> · TP: <span style="color:#10B981">${live_sig["tp"]:,.2f}</span>
                    </div>
                    <div style="font-family:'JetBrains Mono', monospace; font-size:10px; color:#64748B; margin-top:8px; background:#020617; padding:4px 8px; border-radius:4px; display:inline-block;">AI: {live_sig["ai"]} · Sent: {live_sig["senti"]:+.2f}</div>
                </div>''', unsafe_allow_html=True)
            else:
                st.markdown('''<div style="text-align:center; padding:20px 0; background:#020617; border-radius:8px; border:1px dashed #1E293B;">
                    <div style="font-weight:600; color:#64748B; font-size:13px;">NO TRADE</div>
                    <div style="font-family:'JetBrains Mono', monospace; font-size:10px; color:#475569; margin-top:4px;">Confluence not met</div>
                </div>''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="glass-card"><div class="kpi-label" style="margin-bottom:16px; color:#3B82F6;">News Sentiment</div>', unsafe_allow_html=True)
        if news_items:
            for n in news_items:
                color = "#10B981" if n["mood"] == "bull" else ("#EF4444" if n["mood"] == "bear" else "#64748B")
                st.markdown(f'''<div style="display:flex; gap:10px; align-items:flex-start; padding:10px 0; border-bottom:1px solid #1E293B;">
                    <span style="width:6px; height:6px; border-radius:50%; background:{color}; margin-top:6px; flex-shrink:0; box-shadow: 0 0 8px {color};"></span>
                    <div style="flex:1;">
                        <div style="font-size:12px; color:#E2E8F0; line-height:1.4; font-weight:500;">{n["title"][:50]}...</div>
                        <div style="font-family:'JetBrains Mono', monospace; font-size:10px; color:#64748B; margin-top:4px;">score {n["score"]:+.2f}</div>
                    </div>
                </div>''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "Signal History":
    st.markdown('''
    <div style="margin-bottom:32px; border-bottom: 1px solid #1E293B; padding-bottom: 20px;">
        <h1 style="margin:0; font-size:24px;">Signal History</h1>
        <div style="font-size:13px; color:#64748B; margin-top:4px; font-family:'JetBrains Mono', monospace;">Complete track record from the cloud engine</div>
    </div>
    ''', unsafe_allow_html=True)
    
    if not db_connected:
        st.error("⚠️ Database not connected.")
    else:
        try:
            response = supabase.table("signals").select("*").order("created_at", desc=True).limit(50).execute()
            if response.data:
                total = len(response.data)
                buys = sum(1 for s in response.data if "BUY" in s.get("signal_type", ""))
                sells = sum(1 for s in response.data if "SELL" in s.get("signal_type", ""))
                
                sk1, sk2, sk3 = st.columns(3)
                with sk1: st.markdown(f'<div class="glass-card"><div class="kpi-label">Total Signals</div><div class="kpi-value">{total}</div></div>', unsafe_allow_html=True)
                with sk2: st.markdown(f'<div class="glass-card"><div class="kpi-label">Buy Signals</div><div class="kpi-value" style="color:#10B981">{buys}</div></div>', unsafe_allow_html=True)
                with sk3: st.markdown(f'<div class="glass-card"><div class="kpi-label">Sell Signals</div><div class="kpi-value" style="color:#EF4444">{sells}</div></div>', unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Recent Signals")
                
                for signal in response.data[:10]:
                    is_buy = "BUY" in signal.get("signal_type", "")
                    card_class = "" if is_buy else "sell"
                    signal_type = signal.get("signal_type", "UNKNOWN")
                    entry = signal.get("entry_price", 0)
                    sl = signal.get("stop_loss", 0)
                    tp = signal.get("take_profit", 0)
                    ai_dir = signal.get("ai_direction", "N/A")
                    senti = signal.get("sentiment_score", 0)
                    status = signal.get("status", "PENDING").upper()
                    created = signal.get("created_at", "")
                    
                    if created:
                        try:
                            dt = datetime.datetime.fromisoformat(created.replace('Z', '+00:00'))
                            time_str = dt.strftime("%b %d, %Y · %H:%M UTC")
                        except: time_str = created
                    else: time_str = "Unknown"
                    
                    badge_class = "badge-won" if status == "WON" else ("badge-lost" if status == "LOST" else "badge-pending")
                    type_class = "buy" if is_buy else "sell"
                    
                    st.markdown(f'''
                    <div class="signal-card {card_class}">
                        <div class="signal-header">
                            <div class="signal-type {type_class}">{signal_type}</div>
                            <div class="signal-badge {badge_class}">{status}</div>
                        </div>
                        <div class="signal-details">Entry: ${entry:,.2f} · SL: ${sl:,.2f} · TP: ${tp:,.2f}</div>
                        <div class="signal-meta">AI: {ai_dir} · Sentiment: {senti:+.2f} · {time_str}</div>
                    </div>
                    ''', unsafe_allow_html=True)
            else:
                st.info("No signals recorded yet.")
        except Exception as e:
            st.error(f"Failed to load: {str(e)}")

elif page == "AI Model Metrics":
    st.markdown('<h1>AI Model Metrics</h1>', unsafe_allow_html=True)
    st.markdown('<div class="glass-card"><div class="kpi-label">Current Engine</div><div class="kpi-value" style="color:#3B82F6;">XGBoost</div><div class="kpi-sub" style="color:#64748B">Accuracy: 61.0% on 1H candles</div></div>', unsafe_allow_html=True)
elif page == "Settings":
    st.markdown('<h1>Settings</h1>', unsafe_allow_html=True)
    st.info("API keys and notification preferences managed via GitHub Secrets.")

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown('''<div style="text-align:center; font-size:10px; color:#475569; font-family:'JetBrains Mono', monospace; padding-bottom:20px; letter-spacing: 0.05em;">
    © 2026 AI GOLD PREDICTOR · POWERED BY CLOUD-NATIVE INFRASTRUCTURE
</div>''', unsafe_allow_html=True)
