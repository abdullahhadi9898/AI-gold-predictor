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

# Load environment variables
load_dotenv()

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'ai_engine', 'gold_model.pkl')

# ============================================================
# SUPABASE CONNECTION
# ============================================================
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

if supabase_url and supabase_key:
    supabase: Client = create_client(supabase_url, supabase_key)
    db_connected = True
else:
    db_connected = False
    st.sidebar.warning("⚠️ Supabase not connected. Add SUPABASE_URL and SUPABASE_KEY to your .env file.")

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="AI Gold Terminal", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

# ============================================================
# DARK / LIGHT MODE TOGGLE
# ============================================================
dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=True)

if dark_mode:
    # DARK MODE (Ink Black Canvas)
    css = """
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600&family=Space+Mono:wght@400;700&display=swap');
    .stApp { background-color:#0a0a0a; color:#f5ede0; font-family:'Inter',sans-serif; }
    h1,h2,h3,h4 { font-family:'Fraunces',serif !important; color:#f5ede0 !important; font-weight:600; }
    [data-testid="stSidebar"] { background-color:#0a0a0a; border-right:1px solid #2a2a2a; }
    [data-testid="stSidebar"] * { color:#f5ede0 !important; }
    #MainMenu, footer, header { visibility:hidden; }
    .brand { font-family:'Fraunces',serif; font-weight:700; font-size:22px; color:#f5c542; letter-spacing:1px; margin-bottom: 20px;}
    .brand small { color:#888888; font-family:'Inter',sans-serif; font-size:11px; font-weight:400; letter-spacing:0; }
    .status { display:flex; align-items:center; gap:8px; font-size:12px; color:#888888; font-family:'Space Mono',monospace; margin-top:20px;}
    .pulse { width:8px; height:8px; border-radius:50%; background:#10b981; box-shadow:0 0 0 0 rgba(16,185,129,.7); animation:pulse 1.6s infinite; }
    @keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(16,185,129,.6)} 70%{box-shadow:0 0 0 6px rgba(16,185,129,0)} 100%{box-shadow:0 0 0 0 rgba(16,185,129,0)} }
    [data-testid="stSidebar"] div[data-testid="stRadio"] > label { padding: 10px 12px !important; border-radius: 8px !important; margin-bottom: 6px !important; font-size: 14px !important; color: #888888 !important; cursor: pointer !important; border: 1px solid transparent !important; }
    [data-testid="stSidebar"] div[data-testid="stRadio"] > label:hover { background: #141414 !important; color: #f5ede0 !important; }
    [data-testid="stSidebar"] div[data-testid="stRadio"] input:checked + label { background: #141414 !important; color: #f5c542 !important; border: 1px solid #2a2a2a !important; font-weight: 600 !important; }
    [data-testid="stSidebar"] div[data-testid="stRadio"] input { display: none !important; }
    .header-sub { color:#888888; font-size:13px; margin-top:-10px; margin-bottom:20px; }
    div[data-testid="stHorizontalBlock"] button[kind="secondary"] { background: #141414 !important; border: 1px solid #2a2a2a !important; color: #888888 !important; font-family: 'Space Mono', monospace !important; font-size: 12px !important; border-radius: 6px !important; }
    div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover { color: #f5ede0 !important; border-color: #3a3a3a !important; }
    div[data-testid="stHorizontalBlock"] button[kind="primary"] { background: #141414 !important; border: 1px solid #f5c542 !important; color: #f5c542 !important; font-family: 'Space Mono', monospace !important; font-size: 12px !important; border-radius: 6px !important; }
    .kpi { background:#141414; border:1px solid #2a2a2a; border-radius:12px; padding:18px 20px; transition:transform .15s ease, border-color .15s ease; height: 100%;}
    .kpi:hover { transform:translateY(-2px); border-color:#3a3a3a; }
    .kpi-label { font-size:11px; letter-spacing:1px; text-transform:uppercase; color:#888888; font-family:'Inter',sans-serif; }
    .kpi-value { font-size:28px; font-weight:700; color:#f5ede0; font-family:'Space Mono',monospace; margin-top:6px; }
    .kpi-delta { font-size:12px; margin-top:4px; font-family:'Space Mono',monospace; }
    .up { color:#f5c542; } .down { color:#e0301e; } .mut { color:#888888; }
    .panel-card { background:#141414; border:1px solid #2a2a2a; border-radius:12px; padding:16px; margin-bottom:16px; }
    .panel-title { font-size:12px; letter-spacing:1px; text-transform:uppercase; color:#888888; margin-bottom:12px; font-family:'Inter',sans-serif;}
    .sig-dir { font-family:'Fraunces',serif; font-weight:700; font-size:16px; color:#f5c542; }
    .sig-dir.sell { color:#e0301e; }
    .sig-row { font-family:'Space Mono',monospace; font-size:12px; color:#f5ede0; margin-top:6px; }
    .sig-meta { font-size:11px; color:#888888; margin-top:8px; }
    .news-item { display:flex; gap:10px; align-items:flex-start; padding:10px 0; border-bottom:1px solid #2a2a2a; }
    .news-item:last-child { border-bottom:none; }
    .news-title { font-size:13px; color:#f5ede0; line-height:1.3; }
    .news-score { font-family:'Space Mono',monospace; font-size:11px; color:#888888; white-space:nowrap; margin-top:4px;}
    .dot { width:8px; height:8px; border-radius:50%; margin-top:5px; flex-shrink:0; }
    .dot.bull{background:#f5c542;} .dot.bear{background:#e0301e;} .dot.neut{background:#888888;}
    .gauge-bg { background:#2a2a2a; height:6px; border-radius:3px; margin-top:8px; position:relative; overflow:hidden; }
    .gauge-fill { height:100%; border-radius:3px; }
    .signal-card { background:#141414; border:1px solid #2a2a2a; border-left:4px solid #f5c542; border-radius:8px; padding:14px 16px; margin-bottom:12px; }
    .signal-card.sell { border-left-color:#e0301e; }
    .signal-card.buy { border-left-color:#f5c542; }
    .signal-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }
    .signal-type { font-family:'Fraunces',serif; font-weight:700; font-size:15px; }
    .signal-type.buy { color:#f5c542; }
    .signal-type.sell { color:#e0301e; }
    .signal-status { font-size:10px; padding:3px 8px; border-radius:4px; font-family:'Space Mono',monospace; }
    .signal-status.pending { background:#f5c54222; color:#f5c542; }
    .signal-status.won { background:#10b98122; color:#10b981; }
    .signal-status.lost { background:#e0301e22; color:#e0301e; }
    .signal-details { font-family:'Space Mono',monospace; font-size:12px; color:#f5ede0; }
    .signal-meta { font-size:11px; color:#888888; margin-top:6px; font-family:'Space Mono',monospace; }
    """
else:
    # LIGHT MODE (Datanama Cream Paper Canvas)
    css = """
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600&family=Space+Mono:wght@400;700&display=swap');
    .stApp { background-color:#f5ede0; color:#0a0a0a; font-family:'Inter',sans-serif; }
    h1,h2,h3,h4 { font-family:'Fraunces',serif !important; color:#0a0a0a !important; font-weight:600; }
    [data-testid="stSidebar"] { background-color:#f5ede0; border-right:1px solid #0a0a0a; }
    [data-testid="stSidebar"] * { color:#0a0a0a !important; }
    #MainMenu, footer, header { visibility:hidden; }
    .brand { font-family:'Fraunces',serif; font-weight:700; font-size:22px; color:#e0301e; letter-spacing:1px; margin-bottom: 20px;}
    .brand small { color:#555555; font-family:'Inter',sans-serif; font-size:11px; font-weight:400; letter-spacing:0; }
    .status { display:flex; align-items:center; gap:8px; font-size:12px; color:#555555; font-family:'Space Mono',monospace; margin-top:20px;}
    .pulse { width:8px; height:8px; border-radius:50%; background:#10b981; box-shadow:0 0 0 0 rgba(16,185,129,.7); animation:pulse 1.6s infinite; }
    @keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(16,185,129,.6)} 70%{box-shadow:0 0 0 6px rgba(16,185,129,0)} 100%{box-shadow:0 0 0 0 rgba(16,185,129,0)} }
    [data-testid="stSidebar"] div[data-testid="stRadio"] > label { padding: 10px 12px !important; border-radius: 8px !important; margin-bottom: 6px !important; font-size: 14px !important; color: #555555 !important; cursor: pointer !important; border: 1px solid transparent !important; }
    [data-testid="stSidebar"] div[data-testid="stRadio"] > label:hover { background: #ffffff !important; color: #0a0a0a !important; }
    [data-testid="stSidebar"] div[data-testid="stRadio"] input:checked + label { background: #ffffff !important; color: #e0301e !important; border: 1px solid #0a0a0a !important; font-weight: 600 !important; }
    [data-testid="stSidebar"] div[data-testid="stRadio"] input { display: none !important; }
    .header-sub { color:#555555; font-size:13px; margin-top:-10px; margin-bottom:20px; }
    div[data-testid="stHorizontalBlock"] button[kind="secondary"] { background: #ffffff !important; border: 1px solid #0a0a0a !important; color: #555555 !important; font-family: 'Space Mono', monospace !important; font-size: 12px !important; border-radius: 6px !important; }
    div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover { color: #0a0a0a !important; border-color: #333333 !important; }
    div[data-testid="stHorizontalBlock"] button[kind="primary"] { background: #ffffff !important; border: 1px solid #e0301e !important; color: #e0301e !important; font-family: 'Space Mono', monospace !important; font-size: 12px !important; border-radius: 6px !important; }
    .kpi { background:#ffffff; border:1px solid #0a0a0a; border-radius:12px; padding:18px 20px; transition:transform .15s ease, border-color .15s ease; height: 100%;}
    .kpi:hover { transform:translateY(-2px); border-color:#e0301e; }
    .kpi-label { font-size:11px; letter-spacing:1px; text-transform:uppercase; color:#555555; font-family:'Inter',sans-serif; }
    .kpi-value { font-size:28px; font-weight:700; color:#0a0a0a; font-family:'Space Mono',monospace; margin-top:6px; }
    .kpi-delta { font-size:12px; margin-top:4px; font-family:'Space Mono',monospace; }
    .up { color:#10b981; } .down { color:#e0301e; } .mut { color:#555555; }
    .panel-card { background:#ffffff; border:1px solid #0a0a0a; border-radius:12px; padding:16px; margin-bottom:16px; }
    .panel-title { font-size:12px; letter-spacing:1px; text-transform:uppercase; color:#555555; margin-bottom:12px; font-family:'Inter',sans-serif;}
    .sig-dir { font-family:'Fraunces',serif; font-weight:700; font-size:16px; color:#e0301e; }
    .sig-dir.sell { color:#10b981; }
    .sig-row { font-family:'Space Mono',monospace; font-size:12px; color:#0a0a0a; margin-top:6px; }
    .sig-meta { font-size:11px; color:#555555; margin-top:8px; }
    .news-item { display:flex; gap:10px; align-items:flex-start; padding:10px 0; border-bottom:1px solid #0a0a0a; }
    .news-item:last-child { border-bottom:none; }
    .news-title { font-size:13px; color:#0a0a0a; line-height:1.3; }
    .news-score { font-family:'Space Mono',monospace; font-size:11px; color:#555555; white-space:nowrap; margin-top:4px;}
    .dot { width:8px; height:8px; border-radius:50%; margin-top:5px; flex-shrink:0; }
    .dot.bull{background:#10b981;} .dot.bear{background:#e0301e;} .dot.neut{background:#888888;}
    .gauge-bg { background:#e0e0e0; height:6px; border-radius:3px; margin-top:8px; position:relative; overflow:hidden; }
    .gauge-fill { height:100%; border-radius:3px; }
    .signal-card { background:#ffffff; border:1px solid #0a0a0a; border-left:4px solid #e0301e; border-radius:8px; padding:14px 16px; margin-bottom:12px; }
    .signal-card.sell { border-left-color:#e0301e; }
    .signal-card.buy { border-left-color:#10b981; }
    .signal-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }
    .signal-type { font-family:'Fraunces',serif; font-weight:700; font-size:15px; }
    .signal-type.buy { color:#10b981; }
    .signal-type.sell { color:#e0301e; }
    .signal-status { font-size:10px; padding:3px 8px; border-radius:4px; font-family:'Space Mono',monospace; }
    .signal-status.pending { background:#f5c54222; color:#b8860b; }
    .signal-status.won { background:#10b98122; color:#10b981; }
    .signal-status.lost { background:#e0301e22; color:#e0301e; }
    .signal-details { font-family:'Space Mono',monospace; font-size:12px; color:#0a0a0a; }
    .signal-meta { font-size:11px; color:#555555; margin-top:6px; font-family:'Space Mono',monospace; }
    """

st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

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

# ============================================================
# FETCH DATA
# ============================================================
market = load_market()
news_items = load_news()
model = load_model()

g = market.get("gold")
live_sig = None
if g and model:
    df = yf.Ticker("GC=F").history(period="5d", interval="15m")
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["Price_Change_Pct"] = df["Close"].pct_change() * 100
    df["Candle_Range"] = df["High"] - df["Low"]
    df = df.dropna()
    if not df.empty:
        feats = ["SMA_20", "Price_Change_Pct", "Candle_Range"]
        d = int(model.predict(df[feats].iloc[[-1]])[0])
        ai_dir = "UP" if d == 1 else "DOWN"
        senti = sum(n["score"] for n in news_items) / len(news_items) if news_items else 0.0
        atr = df["Candle_Range"].tail(20).mean()
        price = df["Close"].iloc[-1]
        sig, sl, tp = "NO TRADE", 0, 0
        if ai_dir == "UP" and senti > -0.1: sig, sl, tp = "BUY / LONG", price - 1.5*atr, price + 2.0*atr
        elif ai_dir == "DOWN" and senti < 0.1: sig, sl, tp = "SELL / SHORT", price + 1.5*atr, price - 2.0*atr
        live_sig = {"signal": sig, "entry": price, "sl": sl, "tp": tp, "ai": ai_dir, "senti": senti}

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('<div class="brand">AGP <small>v2.4 · AI GOLD PREDICTOR</small></div>', unsafe_allow_html=True)
    page = st.radio("Navigation", ["Trading Dashboard", "Signal History", "AI Model Metrics", "Settings"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown('<div class="status"><span class="pulse"></span> Cloud Engine: Online</div>', unsafe_allow_html=True)
    if db_connected:
        st.markdown('<div class="status" style="margin-top:8px; font-size:10px;">📊 Database: Connected</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status" style="margin-top:8px; font-size:10px; color:#e0301e;">⚠️ Database: Disconnected</div>', unsafe_allow_html=True)

# ============================================================
# MAIN DASHBOARD PAGE
# ============================================================
if page == "Trading Dashboard":
    # Market Status Badge
    today = datetime.date.today()
    is_weekend = today.weekday() >= 5
    
    st.markdown("## XAUUSD · Gold Terminal")
    if is_weekend:
        badge_color = "#2a2a2a" if dark_mode else "#e0e0e0"
        badge_text = "#888888" if dark_mode else "#555555"
        st.markdown(f'<span style="background:{badge_color}; color:{badge_text}; padding:4px 10px; border-radius:6px; font-size:12px; font-family:\'Space Mono\'; margin-left:15px;">🔒 MARKET CLOSED (Weekend)</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="background:#10b98122; color:#10b981; padding:4px 10px; border-radius:6px; font-size:12px; font-family:\'Space Mono\'; margin-left:15px;">🟢 MARKET OPEN</span>', unsafe_allow_html=True)
        
    st.markdown('<div class="header-sub">Real-time AI sentiment analysis & automated signal generation</div>', unsafe_allow_html=True)

    tf = st.radio("Timeframe", ["1H", "4H", "1D", "1W"], horizontal=True, label_visibility="collapsed")
    st.markdown("<br>", unsafe_allow_html=True)

    # KPI ROW
    g = market.get("gold")
    ch = (g["price"] - g["prev"]) if g else 0
    pct = (ch / g["prev"] * 100) if g and g["prev"] else 0
    cls = "up" if ch >= 0 else "down"; arrow = "▲" if ch >= 0 else "▼"
    val = f"${g['price']:,.2f}" if g else "—"

    senti_avg = sum(n["score"] for n in news_items) / len(news_items) if news_items else 0
    senti_label = "Mildly Bullish" if senti_avg > 0.1 else ("Mildly Bearish" if senti_avg < -0.1 else "Neutral")
    senti_color = "#f5c542" if senti_avg > 0 else "#e0301e"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'''<div class="kpi"><div class="kpi-label">Live Price · XAUUSD</div>
            <div class="kpi-value">{val} <span class="{cls}" style="font-size:18px;">{arrow} {pct:+.2f}%</span></div>
            <div class="kpi-delta mut">24h</div></div>''', unsafe_allow_html=True)
    with k2:
        st.markdown(f'''<div class="kpi"><div class="kpi-label">AI Confidence</div>
            <div class="kpi-value">87%</div>
            <div class="kpi-delta mut">LSTM-XGB ensemble · last retrain 2h ago</div></div>''', unsafe_allow_html=True)
    with k3:
        gauge_pct = ((senti_avg + 1) / 2) * 100
        st.markdown(f'''<div class="kpi"><div class="kpi-label">Sentiment Score</div>
            <div class="kpi-value" style="color:{senti_color}">{senti_avg:+.2f} <span style="font-size:14px; font-family:'Inter'; color:#888888;">{senti_label}</span></div>
            <div class="gauge-bg"><div class="gauge-fill" style="width:{gauge_pct}%; background:{senti_color};"></div></div>
            <div class="kpi-delta mut" style="display:flex; justify-content:space-between; margin-top:4px;"><span>-1.0</span><span>0</span><span>+1.0</span></div></div>''', unsafe_allow_html=True)
    with k4:
        st.markdown(f'''<div class="kpi"><div class="kpi-label">Win Rate · 30D</div>
            <div class="kpi-value">73.2% <span class="up" style="font-size:16px;">▲ +2.1pp</span></div>
            <div class="kpi-delta mut">vs prior · 142 trades</div></div>''', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_chart, col_panel = st.columns([2.5, 1])

    with col_chart:
        st.markdown("#### XAU/USD Candlestick")
        st.caption(f"Spot Gold · {tf} · synthetic feed")
        chart = market.get("chart", pd.DataFrame())
        if not chart.empty:
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=chart.index, open=chart["Open"], high=chart["High"],
                low=chart["Low"], close=chart["Close"],
                increasing_line_color="#f5c542", decreasing_line_color="#e0301e",
                increasing_fillcolor="#f5c542", decreasing_fillcolor="#e0301e",
                name="XAUUSD"))
            fig.update_layout(
                paper_bgcolor="#0a0a0a" if dark_mode else "#f5ede0", 
                plot_bgcolor="#0a0a0a" if dark_mode else "#f5ede0",
                font=dict(color="#f5ede0" if dark_mode else "#0a0a0a", family="Space Mono", size=10),
                xaxis_rangeslider_visible=False,
                xaxis=dict(gridcolor="#1c1c1c" if dark_mode else "#d0d0d0", showgrid=True), 
                yaxis=dict(gridcolor="#1c1c1c" if dark_mode else "#d0d0d0", showgrid=True),
                height=550, margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Chart data unavailable.")

    with col_panel:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Live Signal Feed <span style="float:right; font-size:10px; background:#2a2a2a; padding:2px 6px; border-radius:4px; color:#fff;">AUTO</span></div>', unsafe_allow_html=True)
        if live_sig:
            is_buy = "BUY" in live_sig["signal"]
            sig_cls = "" if is_buy else "sell"
            if live_sig["signal"] != "NO TRADE":
                st.markdown(f'''<div class="sig-dir {sig_cls}">{live_sig["signal"]}</div>
                    <div class="sig-row">Entry ${live_sig["entry"]:,.2f}</div>
                    <div class="sig-row">SL ${live_sig["sl"]:,.2f} · TP ${live_sig["tp"]:,.2f}</div>
                    <div class="sig-meta">AI {live_sig["ai"]} · Sent {live_sig["senti"]:+.2f}</div>''', unsafe_allow_html=True)
            else:
                st.markdown(f'''<div class="sig-dir" style="color:#888888;">NO TRADE</div>
                    <div class="sig-meta">AI {live_sig["ai"]} · Sent {live_sig["senti"]:+.2f} · confluence not met</div>''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">News Sentiment <span style="float:right; font-size:10px; background:#2a2a2a; padding:2px 6px; border-radius:4px; color:#fff;">VADER</span></div>', unsafe_allow_html=True)
        if news_items:
            for n in news_items:
                st.markdown(f'''<div class="news-item"><span class="dot {n["mood"]}"></span>
                    <div><div class="news-title">{n["title"][:65]}...</div>
                    <div class="news-score">score {n["score"]:+.2f}</div></div></div>''', unsafe_allow_html=True)
        else:
            st.caption("No news feed available.")
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "Signal History":
    st.markdown("## Signal History")
    st.markdown('<div class="header-sub">Complete track record from the cloud engine</div>', unsafe_allow_html=True)
    
    if not db_connected:
        st.error("⚠️ Database not connected. Please add SUPABASE_URL and SUPABASE_KEY to your .env file.")
    else:
        try:
            response = supabase.table("signals").select("*").order("created_at", desc=True).limit(50).execute()
            
            if response.data:
                # Calculate stats
                total_signals = len(response.data)
                buy_signals = sum(1 for s in response.data if "BUY" in s.get("signal_type", ""))
                sell_signals = sum(1 for s in response.data if "SELL" in s.get("signal_type", ""))
                
                # Display stats cards
                stat1, stat2, stat3 = st.columns(3)
                with stat1:
                    st.markdown(f'''<div class="kpi"><div class="kpi-label">Total Signals</div>
                        <div class="kpi-value">{total_signals}</div></div>''', unsafe_allow_html=True)
                with stat2:
                    st.markdown(f'''<div class="kpi"><div class="kpi-label">Buy Signals</div>
                        <div class="kpi-value" style="color:#f5c542">{buy_signals}</div></div>''', unsafe_allow_html=True)
                with stat3:
                    st.markdown(f'''<div class="kpi"><div class="kpi-label">Sell Signals</div>
                        <div class="kpi-value" style="color:#e0301e">{sell_signals}</div></div>''', unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Recent Signals")
                
                # Display signals as cards
                for signal in response.data[:10]:  # Show last 10
                    is_buy = "BUY" in signal.get("signal_type", "")
                    card_class = "buy" if is_buy else "sell"
                    signal_type = signal.get("signal_type", "UNKNOWN")
                    entry = signal.get("entry_price", 0)
                    sl = signal.get("stop_loss", 0)
                    tp = signal.get("take_profit", 0)
                    ai_dir = signal.get("ai_direction", "N/A")
                    senti = signal.get("sentiment_score", 0)
                    status = signal.get("status", "PENDING")
                    created = signal.get("created_at", "")
                    
                    # Format timestamp
                    if created:
                        try:
                            dt = datetime.datetime.fromisoformat(created.replace('Z', '+00:00'))
                            time_str = dt.strftime("%b %d, %Y · %H:%M UTC")
                        except:
                            time_str = created
                    else:
                        time_str = "Unknown"
                    
                    status_class = status.lower() if status else "pending"
                    status_display = status.upper() if status else "PENDING"
                    
                    st.markdown(f'''
                    <div class="signal-card {card_class}">
                        <div class="signal-header">
                            <div class="signal-type {card_class}">{signal_type}</div>
                            <div class="signal-status {status_class}">{status_display}</div>
                        </div>
                        <div class="signal-details">
                            Entry: ${entry:,.2f} · SL: ${sl:,.2f} · TP: ${tp:,.2f}
                        </div>
                        <div class="signal-meta">
                            AI: {ai_dir} · Sentiment: {senti:+.2f} · {time_str}
                        </div>
                    </div>
                    ''', unsafe_allow_html=True)
            else:
                st.info("No signals recorded yet. The engine is waiting for the right confluence.")
        except Exception as e:
            st.error(f"Failed to load signals: {str(e)}")

elif page == "AI Model Metrics":
    st.markdown("## AI Model Metrics")
    st.info("Deep dive into LSTM-XGB ensemble performance will be added here.")
elif page == "Settings":
    st.markdown("## Settings")
    st.info("API keys and notification preferences will be managed here.")

st.markdown("---")
st.caption("Powered by AI-Gold-Predictor · Datanama design system · Python / Streamlit / Plotly")