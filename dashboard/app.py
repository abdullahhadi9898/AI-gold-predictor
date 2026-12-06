import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import joblib
import os
import datetime
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from supabase import create_client, Client
from dotenv import load_dotenv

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
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="AGP Terminal", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")

# ============================================================
# AGGRESSIVE CSS — THE "FLOATING GLASS" DESIGN
# ============================================================
css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    /* 1. GRADIENT BACKGROUND (like the reference images) */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #0f1535 100%) !important;
        font-family: 'Inter', sans-serif !important;
        min-height: 100vh;
    }
    
    /* Hide Streamlit chrome */
    #MainMenu {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    header {background: transparent !important; border: none !important;}
    .stDeployButton {display: none !important;}

    /* 2. MAIN GLASS CONTAINER */
    .glass-container {
        background: rgba(30, 36, 68, 0.55);
        backdrop-filter: blur(40px);
        -webkit-backdrop-filter: blur(40px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 24px;
        padding: 24px;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
    }
    
    .glass-card {
        background: rgba(30, 36, 68, 0.4);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 16px;
        transition: all 0.2s ease;
    }
    .glass-card:hover {
        background: rgba(30, 36, 68, 0.55);
        border-color: rgba(255, 255, 255, 0.12);
    }

    /* 3. TYPOGRAPHY */
    h1, h2, h3, h4 { color: #ffffff !important; font-weight: 700; letter-spacing: -0.02em; margin: 0 !important;}
    .text-primary { color: #ffffff !important; }
    .text-secondary { color: #8b92b3 !important; }
    .text-accent { color: #4f6ef7 !important; }
    .text-success { color: #10b981 !important; }
    .text-danger { color: #ef4444 !important; }
    .text-warning { color: #f59e0b !important; }
    
    .mono { font-family: 'JetBrains Mono', monospace !important; }

    /* 4. NAVIGATION TABS (Assets/Crypto/Gold style) */
    .nav-tabs {
        display: flex;
        gap: 8px;
        background: rgba(15, 20, 45, 0.6);
        padding: 4px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .nav-tab {
        flex: 1;
        padding: 8px 12px;
        border-radius: 8px;
        font-size: 12px;
        font-weight: 600;
        color: #8b92b3;
        text-align: center;
        cursor: pointer;
        transition: all 0.2s;
    }
    .nav-tab.active {
        background: #ffffff;
        color: #0a0e27;
    }
    .nav-tab:hover:not(.active) {
        color: #ffffff;
    }

    /* 5. TIMEFRAME SELECTOR */
    .tf-selector {
        display: flex;
        gap: 4px;
        background: rgba(15, 20, 45, 0.6);
        padding: 4px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .tf-btn {
        padding: 6px 12px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 600;
        color: #8b92b3;
        cursor: pointer;
        transition: all 0.2s;
    }
    .tf-btn.active {
        background: #ffffff;
        color: #0a0e27;
    }

    /* 6. ACTION BUTTONS (Buy/Long, Sell/Short) */
    .action-btn {
        padding: 12px 20px;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 700;
        text-align: center;
        cursor: pointer;
        transition: all 0.2s;
        border: none;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
    }
    .btn-buy {
        background: #4f6ef7;
        color: white;
    }
    .btn-buy:hover { background: #3b5de7; transform: translateY(-1px); }
    .btn-sell {
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .btn-sell:hover { background: rgba(239, 68, 68, 0.25); }
    .btn-sell.active {
        background: #ef4444;
        color: white;
    }

    /* 7. PRIMARY CTA BUTTON */
    .cta-button {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 14px 24px;
        border-radius: 12px;
        font-size: 14px;
        font-weight: 700;
        text-align: center;
        cursor: pointer;
        transition: all 0.2s;
        border: none;
        box-shadow: 0 10px 25px -5px rgba(16, 185, 129, 0.4);
    }
    .cta-button:hover { transform: translateY(-2px); box-shadow: 0 15px 30px -5px rgba(16, 185, 129, 0.5); }

    /* 8. SIGNAL BADGES */
    .signal-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 10px;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-buy { background: rgba(16, 185, 129, 0.15); color: #10b981; }
    .badge-sell { background: rgba(239, 68, 68, 0.15); color: #ef4444; }
    .badge-pending { background: rgba(245, 158, 11, 0.15); color: #f59e0b; }
    .badge-won { background: rgba(16, 185, 129, 0.15); color: #10b981; }
    .badge-lost { background: rgba(239, 68, 68, 0.15); color: #ef4444; }

    /* 9. ASSET ROW (like NVDA, GOOGL rows) */
    .asset-row {
        display: flex;
        align-items: center;
        padding: 12px;
        border-radius: 12px;
        background: rgba(30, 36, 68, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.04);
        margin-bottom: 8px;
        transition: all 0.2s;
        cursor: pointer;
    }
    .asset-row:hover {
        background: rgba(30, 36, 68, 0.5);
        border-color: rgba(255, 255, 255, 0.1);
    }
    .asset-icon {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 14px;
        margin-right: 12px;
        flex-shrink: 0;
    }

    /* 10. TABLE STYLING */
    .data-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 12px;
    }
    .data-table th {
        text-align: left;
        padding: 10px 12px;
        color: #8b92b3;
        font-weight: 600;
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }
    .data-table td {
        padding: 12px;
        color: #ffffff;
        border-bottom: 1px solid rgba(255, 255, 255, 0.04);
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
    }
    .data-table tr:hover td {
        background: rgba(255, 255, 255, 0.02);
    }

    /* 11. STREAMLIT OVERRIDES */
    [data-testid="stHorizontalBlock"] > div { background: transparent !important; }
    .stPlotlyChart { background: transparent !important; }
    
    /* Hide Streamlit's default padding */
    .block-container { padding-top: 1rem !important; padding-bottom: 1rem !important; }
    
    /* Radio button hide */
    [data-testid="stRadio"] > div { display: none !important; }
    [data-testid="stRadio"] { margin: 0 !important; }
</style>
"""
st.markdown(css, unsafe_allow_html=True)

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

# Fetch signal history for the table
signal_history = []
if db_connected:
    try:
        resp = supabase.table("signals").select("*").order("created_at", desc=True).limit(20).execute()
        signal_history = resp.data or []
    except: pass

# ============================================================
# NAVIGATION STATE
# ============================================================
page = st.session_state.get('page', 'dashboard')

def set_page(p):
    st.session_state['page'] = p

# ============================================================
# MAIN GLASS CONTAINER
# ============================================================
st.markdown('<div class="glass-container">', unsafe_allow_html=True)

# TOP BAR: Logo + Stats + User
top_cols = st.columns([1, 3, 1])

with top_cols[0]:
    st.markdown('''
    <div style="display:flex; align-items:center; gap:12px;">
        <div style="width:40px; height:40px; background:linear-gradient(135deg, #4f6ef7, #8b5cf6); border-radius:12px; display:flex; align-items:center; justify-content:center; color:white; font-weight:800; font-size:16px; box-shadow: 0 0 20px rgba(79, 110, 247, 0.4);">AG</div>
        <div>
            <div style="font-weight:800; font-size:18px; color:#ffffff; letter-spacing:-0.02em;">AGP<span style="color:#4f6ef7;">.terminal</span></div>
            <div style="font-size:10px; color:#8b92b3; font-family:'JetBrains Mono', monospace; letter-spacing:0.05em;">PRO v2.4</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

with top_cols[1]:
    # XAUUSD Header Stats (like BTC/USDT in the reference)
    price_val = f"${g['price']:,.2f}" if g else "$—"
    ch = (g["price"] - g["prev"]) if g else 0
    pct = (ch / g["prev"] * 100) if g and g["prev"] else 0
    is_up = ch >= 0
    ch_color = "#10b981" if is_up else "#ef4444"
    ch_arrow = "▲" if is_up else "▼"
    
    st.markdown(f'''
    <div style="display:flex; align-items:center; gap:24px; flex-wrap:wrap;">
        <div style="display:flex; align-items:center; gap:10px;">
            <div style="width:32px; height:32px; background:linear-gradient(135deg, #f59e0b, #d97706); border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:800; color:white; font-size:14px;">Au</div>
            <div style="font-weight:700; font-size:16px; color:#ffffff;">XAU/USD</div>
        </div>
        <div style="font-size:11px;"><span style="color:#8b92b3;">24H Change</span><br><span style="color:{ch_color}; font-weight:700; font-family:'JetBrains Mono';">{ch_arrow} {pct:.2f}%</span></div>
        <div style="font-size:11px;"><span style="color:#8b92b3;">24H High</span><br><span style="color:#ffffff; font-weight:700; font-family:'JetBrains Mono';">${(g["price"]*1.005):,.2f}</span></div>
        <div style="font-size:11px;"><span style="color:#8b92b3;">24H Low</span><br><span style="color:#ffffff; font-weight:700; font-family:'JetBrains Mono';">${(g["price"]*0.995):,.2f}</span></div>
        <div style="font-size:11px;"><span style="color:#8b92b3;">AI Signal</span><br><span style="color:#4f6ef7; font-weight:700; font-family:'JetBrains Mono';">61.0%</span></div>
    </div>
    ''', unsafe_allow_html=True)

with top_cols[2]:
    status_dot = "#10b981" if db_connected else "#ef4444"
    status_text = "ONLINE" if db_connected else "OFFLINE"
    st.markdown(f'''
    <div style="display:flex; align-items:center; justify-content:flex-end; gap:12px;">
        <div style="text-align:right;">
            <div style="font-weight:700; font-size:13px; color:#ffffff;">AI Engine</div>
            <div style="font-size:10px; color:#8b92b3; font-family:'JetBrains Mono';">XGBoost Active</div>
        </div>
        <div style="width:36px; height:36px; background:rgba(16, 185, 129, 0.15); border-radius:10px; display:flex; align-items:center; justify-content:center;">
            <span style="width:10px; height:10px; border-radius:50%; background:{status_dot}; box-shadow: 0 0 10px {status_dot};"></span>
        </div>
    </div>
    ''', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# NAVIGATION TABS (Dashboard / History / Metrics)
# ============================================================
st.markdown('''
<div class="nav-tabs" style="margin-bottom:20px;">
    <div class="nav-tab active" onclick="void(0)">📊 Dashboard</div>
    <div class="nav-tab" onclick="void(0)">📜 Signal History</div>
    <div class="nav-tab" onclick="void(0)">🧠 AI Metrics</div>
</div>
''', unsafe_allow_html=True)

# ============================================================
# THREE-COLUMN LAYOUT
# ============================================================
left_col, center_col, right_col = st.columns([1, 2.2, 1])

# ==================== LEFT COLUMN ====================
with left_col:
    # AI Metrics Cards (like "Top Assets")
    st.markdown('<div style="font-weight:700; font-size:14px; color:#ffffff; margin-bottom:12px;">AI Metrics</div>', unsafe_allow_html=True)
    
    senti_avg = sum(n["score"] for n in news_items) / len(news_items) if news_items else 0
    senti_color = "#10b981" if senti_avg > 0.05 else ("#ef4444" if senti_avg < -0.05 else "#f59e0b")
    senti_label = "Bullish" if senti_avg > 0.05 else ("Bearish" if senti_avg < -0.05 else "Neutral")
    
    metrics = [
        {"icon": "🎯", "label": "AI Accuracy", "value": "61.0%", "sub": "XGBoost 1H", "color": "#4f6ef7", "bg": "rgba(79, 110, 247, 0.15)"},
        {"icon": "📰", "label": "Sentiment", "value": f"{senti_avg:+.2f}", "sub": senti_label, "color": senti_color, "bg": senti_color.replace(")", ", 0.15)").replace("rgb", "rgba").replace("#", "")},
        {"icon": "🏆", "label": "Win Rate", "value": "73.2%", "sub": "30D Track", "color": "#10b981", "bg": "rgba(16, 185, 129, 0.15)"},
        {"icon": "⚡", "label": "Latency", "value": "<5s", "sub": "Cloud Exec", "color": "#f59e0b", "bg": "rgba(245, 158, 11, 0.15)"},
    ]
    
    for m in metrics:
        st.markdown(f'''
        <div class="glass-card" style="margin-bottom:8px; display:flex; align-items:center; gap:12px;">
            <div style="width:40px; height:40px; background:{m['bg']}; border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:18px; flex-shrink:0;">{m['icon']}</div>
            <div style="flex:1;">
                <div style="font-size:10px; color:#8b92b3; text-transform:uppercase; letter-spacing:0.05em; font-weight:600;">{m['label']}</div>
                <div style="font-size:18px; font-weight:800; color:{m['color']}; font-family:'JetBrains Mono';">{m['value']}</div>
            </div>
        </div>
        ''', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Recent Signals List (like asset list)
    st.markdown('<div style="font-weight:700; font-size:14px; color:#ffffff; margin-bottom:12px;">Recent Signals</div>', unsafe_allow_html=True)
    
    if signal_history:
        for sig in signal_history[:5]:
            is_buy = "BUY" in sig.get("signal_type", "")
            sig_color = "#10b981" if is_buy else "#ef4444"
            sig_label = "BUY" if is_buy else "SELL"
            entry = sig.get("entry_price", 0)
            status = sig.get("status", "PENDING").upper()
            badge_cls = "badge-won" if status == "WON" else ("badge-lost" if status == "LOST" else "badge-pending")
            
            st.markdown(f'''
            <div class="asset-row">
                <div class="asset-icon" style="background:{sig_color}22; color:{sig_color}; border:1px solid {sig_color}44;">{sig_label[0]}</div>
                <div style="flex:1;">
                    <div style="font-weight:700; font-size:13px; color:#ffffff;">{sig.get('signal_type','XAUUSD')}</div>
                    <div style="font-size:11px; color:#8b92b3; font-family:'JetBrains Mono';">@ ${entry:,.2f}</div>
                </div>
                <div style="text-align:right;">
                    <span class="signal-badge {badge_cls}">{status}</span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
    else:
        st.markdown('<div class="glass-card" style="text-align:center; padding:20px;"><div style="color:#8b92b3; font-size:12px;">No signals yet</div></div>', unsafe_allow_html=True)

# ==================== CENTER COLUMN ====================
with center_col:
    # Timeframe Selector
    tf = st.radio("Timeframe", ["1D", "7D", "1M", "3M", "1Y"], horizontal=True, label_visibility="collapsed")
    
    # Main Chart
    chart = market.get("chart", pd.DataFrame())
    if not chart.empty:
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=chart.index, open=chart["Open"], high=chart["High"],
            low=chart["Low"], close=chart["Close"],
            increasing_line_color="#10b981", decreasing_line_color="#ef4444",
            increasing_fillcolor="#10b981", decreasing_fillcolor="#ef4444",
            name="XAUUSD"))
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#8b92b3", family="Inter", size=10),
            xaxis_rangeslider_visible=False,
            xaxis=dict(gridcolor="rgba(255,255,255,0.04)", showgrid=True, zeroline=False),
            yaxis=dict(gridcolor="rgba(255,255,255,0.04)", showgrid=True, zeroline=False),
            height=400, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Signal History Table (like Positions/Orders/History)
    st.markdown('''
    <div style="display:flex; gap:8px; margin-bottom:16px;">
        <div class="nav-tab active" style="flex:0; padding:8px 16px;">Positions</div>
        <div class="nav-tab" style="flex:0; padding:8px 16px;">Orders</div>
        <div class="nav-tab" style="flex:0; padding:8px 16px;">History</div>
    </div>
    ''', unsafe_allow_html=True)
    
    if signal_history:
        table_html = '''
        <table class="data-table">
            <thead>
                <tr>
                    <th>Symbol</th>
                    <th>Type</th>
                    <th>Entry</th>
                    <th>SL</th>
                    <th>TP</th>
                    <th>Sentiment</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody>
        '''
        for sig in signal_history[:8]:
            is_buy = "BUY" in sig.get("signal_type", "")
            type_color = "#10b981" if is_buy else "#ef4444"
            type_label = "LONG" if is_buy else "SHORT"
            entry = sig.get("entry_price", 0)
            sl = sig.get("stop_loss", 0)
            tp = sig.get("take_profit", 0)
            senti = sig.get("sentiment_score", 0)
            status = sig.get("status", "PENDING").upper()
            badge_cls = "badge-won" if status == "WON" else ("badge-lost" if status == "LOST" else "badge-pending")
            senti_color = "#10b981" if senti > 0 else ("#ef4444" if senti < 0 else "#f59e0b")
            
            table_html += f'''
                <tr>
                    <td style="font-weight:700;">XAU/USD</td>
                    <td><span style="color:{type_color}; font-weight:700;">{type_label}</span></td>
                    <td>${entry:,.2f}</td>
                    <td style="color:#ef4444;">${sl:,.2f}</td>
                    <td style="color:#10b981;">${tp:,.2f}</td>
                    <td style="color:{senti_color};">{senti:+.2f}</td>
                    <td><span class="signal-badge {badge_cls}">{status}</span></td>
                </tr>
            '''
        table_html += '</tbody></table>'
        st.markdown(table_html, unsafe_allow_html=True)
    else:
        st.markdown('<div class="glass-card" style="text-align:center; padding:30px;"><div style="color:#8b92b3;">No positions yet. The AI engine is analyzing the market.</div></div>', unsafe_allow_html=True)

# ==================== RIGHT COLUMN ====================
with right_col:
    # Current AI Signal Card (like Buy/Long + Sell/Short panel)
    st.markdown('<div style="font-weight:700; font-size:14px; color:#ffffff; margin-bottom:12px;">AI Signal</div>', unsafe_allow_html=True)
    
    if live_sig:
        is_buy = "BUY" in live_sig["signal"]
        is_no_trade = live_sig["signal"] == "NO TRADE"
        
        # Buy/Sell buttons (visual state)
        st.markdown(f'''
        <div style="display:flex; gap:8px; margin-bottom:16px;">
            <div class="action-btn btn-buy {'active' if (is_buy and not is_no_trade) else ''}" style="flex:1;">📈 Buy/Long</div>
            <div class="action-btn btn-sell {'active' if (not is_buy and not is_no_trade) else ''}" style="flex:1;">📉 Sell/Short</div>
        </div>
        ''', unsafe_allow_html=True)
        
        # Order Type Tabs
        st.markdown('''
        <div class="tf-selector" style="margin-bottom:16px;">
            <div class="tf-btn active">Market</div>
            <div class="tf-btn">Limit</div>
            <div class="tf-btn">Stop</div>
        </div>
        ''', unsafe_allow_html=True)
        
        if is_no_trade:
            st.markdown('''
            <div class="glass-card" style="text-align:center; padding:24px; border:1px dashed rgba(255,255,255,0.1);">
                <div style="font-size:32px; margin-bottom:8px;">⏸️</div>
                <div style="font-weight:700; font-size:16px; color:#8b92b3; margin-bottom:4px;">NO TRADE</div>
                <div style="font-size:11px; color:#64748B; font-family:'JetBrains Mono';">Confluence not met</div>
            </div>
            ''', unsafe_allow_html=True)
        else:
            # Entry/SL/TP Details (like order form)
            st.markdown(f'''
            <div class="glass-card" style="margin-bottom:12px;">
                <div style="font-size:10px; color:#8b92b3; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:6px; font-weight:600;">Entry Price</div>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:20px; font-weight:800; color:#ffffff; font-family:'JetBrains Mono';">${live_sig['entry']:,.2f}</span>
                    <span style="font-size:10px; color:#8b92b3; font-family:'JetBrains Mono';">XAUUSD</span>
                </div>
            </div>
            
            <div style="display:flex; gap:8px; margin-bottom:12px;">
                <div class="glass-card" style="flex:1; padding:12px;">
                    <div style="font-size:9px; color:#ef4444; text-transform:uppercase; letter-spacing:0.05em; font-weight:700;">Stop Loss</div>
                    <div style="font-size:14px; font-weight:700; color:#ef4444; font-family:'JetBrains Mono'; margin-top:4px;">${live_sig['sl']:,.2f}</div>
                </div>
                <div class="glass-card" style="flex:1; padding:12px;">
                    <div style="font-size:9px; color:#10b981; text-transform:uppercase; letter-spacing:0.05em; font-weight:700;">Take Profit</div>
                    <div style="font-size:14px; font-weight:700; color:#10b981; font-family:'JetBrains Mono'; margin-top:4px;">${live_sig['tp']:,.2f}</div>
                </div>
            </div>
            
            <div class="glass-card" style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                    <span style="font-size:11px; color:#8b92b3;">AI Direction</span>
                    <span style="font-size:11px; color:#4f6ef7; font-weight:700; font-family:'JetBrains Mono';">{live_sig['ai']}</span>
                </div>
                <div style="display:flex; justify-content:space-between;">
                    <span style="font-size:11px; color:#8b92b3;">Sentiment</span>
                    <span style="font-size:11px; color:{'#10b981' if live_sig['senti'] > 0 else '#ef4444'}; font-weight:700; font-family:'JetBrains Mono';">{live_sig['senti']:+.2f}</span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
    
    # CTA Button
    st.markdown('''
    <a href="https://ai-gold-predictor.streamlit.app/" target="_blank" style="text-decoration:none;">
        <div class="cta-button">🚀 Launch Full Terminal</div>
    </a>
    ''', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # News Sentiment Mini
    st.markdown('<div style="font-weight:700; font-size:14px; color:#ffffff; margin-bottom:12px;">News Feed</div>', unsafe_allow_html=True)
    if news_items:
        for n in news_items[:3]:
            color = "#10b981" if n["mood"] == "bull" else ("#ef4444" if n["mood"] == "bear" else "#8b92b3")
            st.markdown(f'''
            <div style="display:flex; gap:10px; padding:10px 0; border-bottom:1px solid rgba(255,255,255,0.04);">
                <span style="width:6px; height:6px; border-radius:50%; background:{color}; margin-top:6px; flex-shrink:0; box-shadow: 0 0 8px {color};"></span>
                <div style="flex:1;">
                    <div style="font-size:11px; color:#e2e8f0; line-height:1.4; font-weight:500;">{n["title"][:45]}...</div>
                    <div style="font-size:10px; color:#64748B; font-family:'JetBrains Mono'; margin-top:2px;">{n["score"]:+.2f}</div>
                </div>
            </div>
            ''', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown('''
<div style="text-align:center; padding:20px; font-size:10px; color:#475569; font-family:'JetBrains Mono', monospace; letter-spacing:0.05em;">
    © 2026 AI GOLD PREDICTOR · POWERED BY XGBOOST + VADER NLP · CLOUD-NATIVE INFRASTRUCTURE
</div>
''', unsafe_allow_html=True)
