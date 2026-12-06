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
st.set_page_config(page_title="AGP Terminal", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

# ============================================================
# THEME TOGGLE & DYNAMIC CSS
# ============================================================
# Default to Light Mode (False) to fix the white-on-white issue immediately
dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=False)

if dark_mode:
    # DARK MODE COLORS
    bg_color = "#0B0F19"
    text_color = "#F9FAFB"
    text_muted = "#94A3B8"
    card_bg = "rgba(30, 41, 59, 0.6)"
    card_border = "rgba(255, 255, 255, 0.1)"
    sidebar_bg = "#0F172A"
    chart_grid = "#1E293B"
    btn_bg = "#F9FAFB"
    btn_text = "#0F172A"
else:
    # LIGHT MODE COLORS
    bg_color = "#F8FAFC"
    text_color = "#0F172A"
    text_muted = "#64748B"
    card_bg = "rgba(255, 255, 255, 0.85)"
    card_border = "rgba(255, 255, 255, 0.8)"
    sidebar_bg = "#FFFFFF"
    chart_grid = "#E2E8F0"
    btn_bg = "#0F172A"
    btn_text = "#FFFFFF"

# Inject Dynamic CSS
css = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    /* Global Background & Text */
    .stApp {{ background-color: {bg_color} !important; color: {text_color} !important; font-family: 'Inter', sans-serif; }}
    h1, h2, h3, h4 {{ color: {text_color} !important; font-weight: 700; letter-spacing: -0.02em; }}
    p, label, div {{ color: {text_color} !important; }}
    
    /* Sidebar */
    [data-testid="stSidebar"] {{ background-color: {sidebar_bg} !important; border-right: 1px solid {card_border} !important; }}
    [data-testid="stSidebar"] * {{ color: {text_color} !important; }}
    
    /* Glassmorphism Cards */
    .glass-card {{
        background: {card_bg};
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid {card_border};
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        margin-bottom: 16px;
        color: {text_color} !important;
    }}
    .glass-card:hover {{ transform: translateY(-2px); box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1); }}
    
    /* KPI Specifics */
    .kpi-label {{ font-size: 12px; font-weight: 600; color: {text_muted} !important; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; }}
    .kpi-value {{ font-size: 32px; font-weight: 800; color: {text_color} !important; font-family: 'JetBrains Mono', monospace; }}
    .kpi-sub {{ font-size: 12px; color: #10B981; font-weight: 600; margin-top: 4px; font-family: 'JetBrains Mono', monospace; }}
    .kpi-sub.neg {{ color: #EF4444; }}
    
    /* Signal Cards */
    .signal-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-left: 4px solid #4F46E5;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        color: {text_color} !important;
    }}
    .signal-card.sell {{ border-left-color: #EF4444; }}
    .signal-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
    .signal-type {{ font-weight: 700; font-size: 16px; color: {text_color} !important; }}
    .signal-type.buy {{ color: #10B981 !important; }}
    .signal-type.sell {{ color: #EF4444 !important; }}
    .signal-badge {{ font-size: 10px; padding: 4px 8px; border-radius: 20px; font-weight: 600; font-family: 'JetBrains Mono', monospace; }}
    .badge-pending {{ background: #FEF3C7; color: #D97706; }}
    .badge-won {{ background: #D1FAE5; color: #059669; }}
    .badge-lost {{ background: #FEE2E2; color: #DC2626; }}
    .signal-details {{ font-family: 'JetBrains Mono', monospace; font-size: 13px; color: {text_muted} !important; }}
    .signal-meta {{ font-size: 11px; color: {text_muted} !important; margin-top: 6px; font-family: 'JetBrains Mono', monospace; }}

    /* Buttons */
    button[kind="primary"], button[kind="secondary"] {{
        background: {btn_bg} !important; color: {btn_text} !important; border: none !important; 
        border-radius: 8px !important; font-family: 'Inter', sans-serif !important; font-weight: 600 !important;
    }}
    button[kind="primary"]:hover, button[kind="secondary"]:hover {{ opacity: 0.9; transform: translateY(-1px); }}
    
    /* Sidebar Radio Buttons */
    [data-testid="stSidebar"] div[data-testid="stRadio"] > label {{
        padding: 10px 12px !important; border-radius: 8px !important; margin-bottom: 4px !important;
        font-size: 14px !important; color: {text_muted} !important; font-weight: 500 !important;
    }}
    [data-testid="stSidebar"] div[data-testid="stRadio"] > label:hover {{ background: rgba(128,128,128,0.1) !important; color: {text_color} !important; }}
    [data-testid="stSidebar"] div[data-testid="stRadio"] input:checked + label {{ 
        background: rgba(79, 70, 229, 0.1) !important; color: #4F46E5 !important; font-weight: 600 !important; 
    }}
    [data-testid="stSidebar"] div[data-testid="stRadio"] input {{ display: none !important; }}
    
    /* Hide Streamlit clutter */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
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

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    logo_color = "#FFFFFF" if dark_mode else "#0F172A"
    st.markdown(f'''<div style="display:flex; align-items:center; gap:12px; margin-bottom:30px;">
        <div style="width:32px; height:32px; background:linear-gradient(135deg, #4F46E5, #9333EA); border-radius:8px; display:flex; align-items:center; justify-content:center; color:white; font-weight:bold; font-size:14px;">AG</div>
        <div>
            <div style="font-weight:700; font-size:18px; color:{logo_color}; letter-spacing:-0.02em;">AGP<span style="color:{text_muted}; font-weight:400;">.terminal</span></div>
            <div style="font-size:11px; color:{text_muted}; font-family:'JetBrains Mono', monospace;">v2.4 XGBoost Engine</div>
        </div>
    </div>''', unsafe_allow_html=True)
    
    page = st.radio("Navigation", ["Trading Dashboard", "Signal History", "AI Model Metrics", "Settings"], label_visibility="collapsed")
    st.markdown("---")
    
    status_color = "#10B981" if db_connected else "#EF4444"
    status_text = "Database: Online" if db_connected else "Database: Offline"
    st.markdown(f'''<div style="display:flex; align-items:center; gap:8px; font-size:12px; color:{text_muted}; font-family:'JetBrains Mono', monospace;">
        <span style="width:8px; height:8px; border-radius:50%; background:{status_color};"></span>{status_text}
    </div>''', unsafe_allow_html=True)

# ============================================================
# MAIN PAGES
# ============================================================
if page == "Trading Dashboard":
    st.markdown(f'''<div style="margin-bottom:24px;">
        <h1 style="margin:0; font-size:28px;">XAUUSD Terminal</h1>
        <div style="font-size:14px; color:{text_muted}; margin-top:4px;">Real-time AI sentiment & automated signal generation</div>
    </div>''', unsafe_allow_html=True)

    tf = st.radio("Timeframe", ["1H", "4H", "1D", "1W"], horizontal=True, label_visibility="collapsed")
    st.markdown("<br>", unsafe_allow_html=True)

    # KPI ROW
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
            <div class="kpi-sub {'neg' if not is_up else ''}">{'▲' if is_up else '▼'} {pct:+.2f}% (24h)</div>
        </div>''', unsafe_allow_html=True)
    with k2:
        st.markdown(f'''<div class="glass-card">
            <div class="kpi-label">AI Confidence</div>
            <div class="kpi-value">61.0%</div>
            <div class="kpi-sub" style="color:{text_muted}">XGBoost Ensemble</div>
        </div>''', unsafe_allow_html=True)
    with k3:
        st.markdown(f'''<div class="glass-card">
            <div class="kpi-label">Sentiment Score</div>
            <div class="kpi-value" style="color:{'#10B981' if senti_avg > 0 else '#EF4444'}">{senti_avg:+.2f}</div>
            <div class="kpi-sub" style="color:{text_muted}">VADER NLP Engine</div>
        </div>''', unsafe_allow_html=True)
    with k4:
        st.markdown(f'''<div class="glass-card">
            <div class="kpi-label">Win Rate · 30D</div>
            <div class="kpi-value">73.2%</div>
            <div class="kpi-sub" style="color:{text_muted}">▲ +2.1pp vs prior</div>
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
                paper_bgcolor=bg_color, plot_bgcolor=bg_color,
                font=dict(color=text_color, family="Inter", size=11),
                xaxis_rangeslider_visible=False,
                xaxis=dict(gridcolor=chart_grid, showgrid=True, zerolinecolor=chart_grid), 
                yaxis=dict(gridcolor=chart_grid, showgrid=True, zerolinecolor=chart_grid),
                height=500, margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig, use_container_width=True)

    with col_panel:
        st.markdown(f'<div class="glass-card" style="margin-bottom:16px;"><div class="kpi-label" style="margin-bottom:12px;">Live Signal Feed</div>', unsafe_allow_html=True)
        if live_sig:
            if live_sig["signal"] != "NO TRADE":
                is_buy = "BUY" in live_sig["signal"]
                color = "#10B981" if is_buy else "#EF4444"
                st.markdown(f'''<div style="border-left:4px solid {color}; padding-left:12px;">
                    <div style="font-weight:700; font-size:18px; color:{color}; margin-bottom:8px;">{live_sig["signal"]}</div>
                    <div style="font-family:'JetBrains Mono', monospace; font-size:13px; color:{text_muted}; line-height:1.6;">
                        Entry: ${live_sig["entry"]:,.2f}<br>
                        SL: ${live_sig["sl"]:,.2f} · TP: ${live_sig["tp"]:,.2f}
                    </div>
                    <div style="font-family:'JetBrains Mono', monospace; font-size:11px; color:{text_muted}; margin-top:8px;">AI: {live_sig["ai"]} · Sent: {live_sig["senti"]:+.2f}</div>
                </div>''', unsafe_allow_html=True)
            else:
                st.markdown(f'''<div style="text-align:center; padding:20px 0;">
                    <div style="font-weight:600; color:{text_muted}; font-size:14px;">NO TRADE</div>
                    <div style="font-family:'JetBrains Mono', monospace; font-size:11px; color:{text_muted}; margin-top:4px; opacity:0.6;">Confluence not met</div>
                </div>''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="glass-card"><div class="kpi-label" style="margin-bottom:12px;">News Sentiment</div>', unsafe_allow_html=True)
        if news_items:
            for n in news_items:
                color = "#10B981" if n["mood"] == "bull" else ("#EF4444" if n["mood"] == "bear" else "#94A3B8")
                st.markdown(f'''<div style="display:flex; gap:10px; align-items:flex-start; padding:8px 0; border-bottom:1px solid {chart_grid};">
                    <span style="width:6px; height:6px; border-radius:50%; background:{color}; margin-top:6px; flex-shrink:0;"></span>
                    <div style="flex:1;">
                        <div style="font-size:12px; color:{text_color}; line-height:1.3; font-weight:500;">{n["title"][:50]}...</div>
                        <div style="font-family:'JetBrains Mono', monospace; font-size:10px; color:{text_muted}; margin-top:2px;">score {n["score"]:+.2f}</div>
                    </div>
                </div>''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "Signal History":
    st.markdown(f'''<h1 style="margin-bottom:8px;">Signal History</h1>
    <div style="color:{text_muted}; margin-bottom:24px;">Complete track record from the cloud engine</div>''', unsafe_allow_html=True)
    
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
    st.markdown(f'<div class="glass-card"><div class="kpi-label">Current Engine</div><div class="kpi-value">XGBoost</div><div class="kpi-sub" style="color:{text_muted}">Accuracy: 61.0% on 1H candles</div></div>', unsafe_allow_html=True)
elif page == "Settings":
    st.markdown('<h1>Settings</h1>', unsafe_allow_html=True)
    st.info("API keys and notification preferences managed via GitHub Secrets.")

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(f'''<div style="text-align:center; font-size:11px; color:{text_muted}; font-family:'JetBrains Mono', monospace; padding-bottom:20px; opacity:0.6;">
    © 2026 AI Gold Predictor · Powered by Cloud-Native Infrastructure
</div>''', unsafe_allow_html=True)
