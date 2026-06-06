import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import requests
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="XAUUSD Analyzer",
    page_icon="🥇",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Rajdhani', sans-serif; }
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0f1628 100%); }
h1,h2,h3 { font-family:'Rajdhani',sans-serif; color:#f0c040 !important; letter-spacing:2px; }
.metric-card { background:linear-gradient(135deg,#111827,#1e2535); border:1px solid #f0c04044;
    border-radius:8px; padding:16px; text-align:center; margin:6px 0; }
.metric-card .value { font-family:'Share Tech Mono',monospace; font-size:1.6rem; font-weight:bold; }
.metric-card .label { font-size:0.85rem; color:#94a3b8; text-transform:uppercase; letter-spacing:1px; }
.buy-signal  { background:linear-gradient(135deg,#052e16,#14532d); border:1px solid #22c55e88; border-radius:8px; padding:16px; margin:8px 0; }
.sell-signal { background:linear-gradient(135deg,#2d0a0a,#7f1d1d); border:1px solid #ef444488; border-radius:8px; padding:16px; margin:8px 0; }
.neutral-signal { background:linear-gradient(135deg,#1c1a05,#3d3600); border:1px solid #eab30888; border-radius:8px; padding:16px; margin:8px 0; }
.signal-title { font-size:1.3rem; font-weight:700; letter-spacing:2px; }
div[data-testid="metric-container"] { background:#111827; border:1px solid #f0c04033; border-radius:6px; padding:10px; }
div[data-testid="metric-container"] label { color:#94a3b8 !important; }
div[data-testid="metric-container"] div[data-testid="stMetricValue"] { color:#f0c040 !important; font-family:'Share Tech Mono',monospace; }
.footer-bar { text-align:center; color:#475569; font-size:0.75rem; padding-top:20px; border-top:1px solid #1e2535; margin-top:30px; }
</style>
""", unsafe_allow_html=True)


# ─── Fast Data Fetch via Stooq ─────────────────────────────────────────────
@st.cache_data(ttl=180, show_spinner=False)
def fetch_data(timeframe):
    """Fetch XAUUSD data from Stooq (fast, no auth needed)"""
    tf_map = {
        "15m": ("15", 5),
        "1h":  ("60", 20),
        "4h":  ("240", 60),
    }
    interval_min, days = tf_map[timeframe]

    # Try Stooq first (fast)
    try:
        import io
        tf_stooq = {"15m": "15", "1h": "60", "4h": "240"}
        url = f"https://stooq.com/q/d/l/?s=xauusd&i={tf_stooq[timeframe]}"
        r = requests.get(url, timeout=8)
        if r.status_code == 200 and len(r.text) > 100:
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = [c.strip() for c in df.columns]
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            df = df.rename(columns={'Open':'Open','High':'High','Low':'Low','Close':'Close','Volume':'Volume'})
            df = df[['Open','High','Low','Close']].dropna()
            if len(df) > 30:
                return df.tail(300)
    except Exception:
        pass

    # Fallback: yfinance
    try:
        import yfinance as yf
        end = datetime.now()
        start = end - timedelta(days=days)
        df = yf.download("GC=F", start=start, end=end, interval=timeframe,
                         progress=False, auto_adjust=True, timeout=10)
        if df.empty:
            df = yf.download("GLD", start=start, end=end, interval=timeframe,
                             progress=False, auto_adjust=True, timeout=10)
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df = df[['Open','High','Low','Close']].dropna()
        return df.tail(300)
    except Exception as e:
        st.error(f"Data fetch failed: {e}")
        return pd.DataFrame()


# ─── Indicators ────────────────────────────────────────────────────────────
def add_indicators(df):
    c = df['Close']
    # RSI
    d = c.diff()
    g = d.where(d>0,0).rolling(14).mean()
    l = (-d.where(d<0,0)).rolling(14).mean()
    df['RSI'] = 100-(100/(1+g/l))
    # MACD
    ema12 = c.ewm(span=12,adjust=False).mean()
    ema26 = c.ewm(span=26,adjust=False).mean()
    df['MACD'] = ema12-ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9,adjust=False).mean()
    df['MACD_Hist'] = df['MACD']-df['MACD_Signal']
    # Bollinger
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df['BB_Upper'] = sma20+2*std20
    df['BB_Mid']   = sma20
    df['BB_Lower'] = sma20-2*std20
    # EMAs
    df['EMA20'] = c.ewm(span=20,adjust=False).mean()
    df['EMA50'] = c.ewm(span=50,adjust=False).mean()
    df['EMA200']= c.ewm(span=200,adjust=False).mean()
    # ATR
    tr = pd.concat([df['High']-df['Low'],
                    (df['High']-c.shift()).abs(),
                    (df['Low']-c.shift()).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()
    # Stochastic
    lo14 = df['Low'].rolling(14).min()
    hi14 = df['High'].rolling(14).max()
    df['StochK'] = 100*(c-lo14)/(hi14-lo14)
    df['StochD'] = df['StochK'].rolling(3).mean()
    return df.dropna()


def support_resistance(df, n=60):
    r = df.tail(n)
    ph, pl = [], []
    H, L = r['High'].values, r['Low'].values
    for i in range(2, len(H)-2):
        if H[i] > H[i-1] and H[i] > H[i-2] and H[i] > H[i+1] and H[i] > H[i+2]:
            ph.append(H[i])
        if L[i] < L[i-1] and L[i] < L[i-2] and L[i] < L[i+1] and L[i] < L[i+2]:
            pl.append(L[i])
    res = round(np.mean(sorted(ph)[-3:]),2) if len(ph)>=3 else round(r['High'].max(),2)
    sup = round(np.mean(sorted(pl)[:3]),2)  if len(pl)>=3 else round(r['Low'].min(),2)
    return sup, res


def get_signal(df, rsi_ob=70, rsi_os=30):
    lat, prv = df.iloc[-1], df.iloc[-2]
    score, reasons = 0, []

    rsi = lat['RSI']
    if rsi < rsi_os:
        score+=2; reasons.append(f"🟢 RSI oversold ({rsi:.1f}) → BUY pressure")
    elif rsi > rsi_ob:
        score-=2; reasons.append(f"🔴 RSI overbought ({rsi:.1f}) → SELL pressure")
    else:
        reasons.append(f"⚪ RSI neutral ({rsi:.1f})")

    if lat['MACD']>lat['MACD_Signal'] and prv['MACD']<=prv['MACD_Signal']:
        score+=3; reasons.append("🟢 MACD bullish crossover → BUY")
    elif lat['MACD']<lat['MACD_Signal'] and prv['MACD']>=prv['MACD_Signal']:
        score-=3; reasons.append("🔴 MACD bearish crossover → SELL")
    elif lat['MACD']>lat['MACD_Signal']:
        score+=1; reasons.append("🟢 MACD above signal → Bullish")
    else:
        score-=1; reasons.append("🔴 MACD below signal → Bearish")

    if lat['EMA20']>lat['EMA50'] and lat['Close']>lat['EMA20']:
        score+=2; reasons.append("🟢 Price above EMA20>EMA50 → Uptrend")
    elif lat['EMA20']<lat['EMA50'] and lat['Close']<lat['EMA20']:
        score-=2; reasons.append("🔴 Price below EMA20<EMA50 → Downtrend")

    if lat['Close']<lat['BB_Lower']:
        score+=1; reasons.append("🟢 Price below lower BB → Reversal up likely")
    elif lat['Close']>lat['BB_Upper']:
        score-=1; reasons.append("🔴 Price above upper BB → Reversal down likely")

    if lat['StochK']<20 and lat['StochK']>lat['StochD']:
        score+=1; reasons.append(f"🟢 Stochastic oversold crossover ({lat['StochK']:.1f})")
    elif lat['StochK']>80 and lat['StochK']<lat['StochD']:
        score-=1; reasons.append(f"🔴 Stochastic overbought crossover ({lat['StochK']:.1f})")

    if score>=3:
        return "BUY 🟢","buy-signal","#22c55e",score,reasons
    elif score<=-3:
        return "SELL 🔴","sell-signal","#ef4444",score,reasons
    else:
        return "NEUTRAL ⚪","neutral-signal","#eab308",score,reasons


def calc_levels(df, signal, atr_mult=1.5, rr=2.0):
    lat   = df.iloc[-1]
    entry = round(float(lat['Close']),2)
    atr   = round(float(lat['ATR']),2)
    sup, res = support_resistance(df)
    sl_dist = atr * atr_mult

    if "BUY" in signal:
        sl  = round(min(entry-sl_dist, sup-atr*0.3), 2)
        tp1 = round(entry+sl_dist*rr, 2)
        tp2 = round(entry+sl_dist*rr*1.6, 2)
        tp3 = round(res, 2)
    elif "SELL" in signal:
        sl  = round(max(entry+sl_dist, res+atr*0.3), 2)
        tp1 = round(entry-sl_dist*rr, 2)
        tp2 = round(entry-sl_dist*rr*1.6, 2)
        tp3 = round(sup, 2)
    else:
        sl  = round(entry-sl_dist, 2)
        tp1 = round(entry+sl_dist*rr, 2)
        tp2 = round(entry+sl_dist*rr*1.6, 2)
        tp3 = round(res, 2)

    sl_pips  = round(abs(entry-sl),2)
    tp1_pips = round(abs(entry-tp1),2)
    rr_actual= round(tp1_pips/sl_pips,2) if sl_pips>0 else 0
    return dict(entry=entry,sl=sl,tp1=tp1,tp2=tp2,tp3=tp3,
                sl_pips=sl_pips,tp1_pips=tp1_pips,rr=rr_actual,
                support=sup,resistance=res,atr=atr)


def build_chart(df, lv, signal, tf):
    fig = make_subplots(rows=3,cols=1,shared_xaxes=True,
                        vertical_spacing=0.03,row_heights=[0.6,0.2,0.2],
                        subplot_titles=(f"XAUUSD {tf.upper()}","RSI","MACD"))

    tail = df.tail(120)

    fig.add_trace(go.Candlestick(x=tail.index,open=tail['Open'],high=tail['High'],
        low=tail['Low'],close=tail['Close'],name="Price",
        increasing_line_color='#22c55e',decreasing_line_color='#ef4444',
        increasing_fillcolor='#22c55e44',decreasing_fillcolor='#ef444444'), row=1,col=1)

    for col,color,dash in [('EMA20','#f0c040','solid'),('EMA50','#60a5fa','dash'),('EMA200','#c084fc','dot')]:
        fig.add_trace(go.Scatter(x=tail.index,y=tail[col],name=col,
            line=dict(color=color,width=1.2,dash=dash),opacity=0.85),row=1,col=1)

    fig.add_trace(go.Scatter(x=tail.index,y=tail['BB_Upper'],name='BB',
        line=dict(color='#475569',width=0.8,dash='dot'),opacity=0.5),row=1,col=1)
    fig.add_trace(go.Scatter(x=tail.index,y=tail['BB_Lower'],
        line=dict(color='#475569',width=0.8,dash='dot'),
        fill='tonexty',fillcolor='rgba(71,85,105,0.05)',showlegend=False),row=1,col=1)

    x0,x1 = tail.index[-40],tail.index[-1]
    for y,color,label,dash in [
        (lv['entry'],'#f0c040','ENTRY','solid'),
        (lv['sl'],   '#ef4444','SL',   'dash'),
        (lv['tp1'],  '#22c55e','TP1',  'dash'),
        (lv['tp2'],  '#86efac','TP2',  'dot'),
        (lv['support'],'#60a5fa','SUP','dot'),
        (lv['resistance'],'#f97316','RES','dot'),
    ]:
        fig.add_shape(type='line',x0=x0,x1=x1,y0=y,y1=y,
                      line=dict(color=color,width=1.5,dash=dash),row=1,col=1)
        fig.add_annotation(x=x1,y=y,text=f" {label}:{y:.1f}",
                           showarrow=False,font=dict(color=color,size=10),
                           xanchor='left',row=1,col=1)

    fig.add_trace(go.Scatter(x=tail.index,y=tail['RSI'],name='RSI',
        line=dict(color='#f0c040',width=1.5)),row=2,col=1)
    for lv2,c2 in [(70,'#ef444488'),(30,'#22c55e88'),(50,'#47556966')]:
        fig.add_hline(y=lv2,line=dict(color=c2,width=0.8,dash='dot'),row=2,col=1)

    colors=['#22c55e' if v>=0 else '#ef4444' for v in tail['MACD_Hist']]
    fig.add_trace(go.Bar(x=tail.index,y=tail['MACD_Hist'],marker_color=colors,opacity=0.6,name='Hist'),row=3,col=1)
    fig.add_trace(go.Scatter(x=tail.index,y=tail['MACD'],line=dict(color='#60a5fa',width=1.2),name='MACD'),row=3,col=1)
    fig.add_trace(go.Scatter(x=tail.index,y=tail['MACD_Signal'],line=dict(color='#f97316',width=1.2),name='Signal'),row=3,col=1)

    fig.update_layout(
        paper_bgcolor='#0a0e1a',plot_bgcolor='#0f1628',
        font=dict(color='#94a3b8',family='Rajdhani'),height=700,
        legend=dict(bgcolor='#111827',bordercolor='#1e2535',borderwidth=1,font=dict(size=10)),
        xaxis_rangeslider_visible=False,
        margin=dict(l=10,r=90,t=35,b=10),
    )
    for i in range(1,4):
        fig.update_xaxes(gridcolor='#1e2535',row=i,col=1)
        fig.update_yaxes(gridcolor='#1e2535',row=i,col=1)
    return fig


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    st.markdown("""
    <div style='text-align:center;padding:12px 0 6px 0;'>
        <span style='font-size:2.4rem;font-family:Rajdhani;font-weight:700;
                     color:#f0c040;letter-spacing:4px;text-shadow:0 0 20px #f0c04044;'>
            🥇 XAUUSD ANALYZER
        </span><br/>
        <span style='color:#64748b;font-size:0.85rem;letter-spacing:3px;'>
            GOLD / USD · LIVE SIGNALS · STOP LOSS & TAKE PROFIT
        </span>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ SETTINGS")
        timeframe = st.selectbox("📊 Timeframe",["15m","1h","4h"],index=1,
            format_func=lambda x:{"15m":"15 Minutes","1h":"1 Hour","4h":"4 Hours"}[x])
        st.markdown("---")
        st.markdown("### 🎯 RISK SETTINGS")
        atr_mult = st.slider("ATR Multiplier (Stop Loss)",1.0,3.0,1.5,0.1)
        rr_ratio = st.slider("Risk:Reward Ratio (TP1)",1.0,5.0,2.0,0.1)
        rsi_ob   = st.slider("RSI Overbought",60,80,70,1)
        rsi_os   = st.slider("RSI Oversold",20,40,30,1)
        st.markdown("---")
        if st.button("🔄 Refresh Data",use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.caption("⚠️ Educational use only. Not financial advice.")

    # ── Load Data ─────────────────────────────────────────────────────────────
    with st.spinner("📡 Loading XAUUSD data..."):
        df_raw = fetch_data(timeframe)

    if df_raw is None or df_raw.empty or len(df_raw) < 50:
        st.error("❌ Could not load data. Please click Refresh.")
        return

    df = add_indicators(df_raw.copy())

    if len(df) < 30:
        st.warning("⚠️ Not enough candles. Try a different timeframe.")
        return

    # ── Signal & Levels ───────────────────────────────────────────────────────
    signal, sig_class, sig_color, score, reasons = get_signal(df, rsi_ob, rsi_os)
    lv = calc_levels(df, signal, atr_mult, rr_ratio)

    # ── Top Metrics ───────────────────────────────────────────────────────────
    c1,c2,c3,c4,c5 = st.columns(5)
    lat = df.iloc[-1]
    c1.metric("💰 Price",     f"${lv['entry']:,.2f}")
    c2.metric("📈 ATR",       f"${lv['atr']:.2f}")
    c3.metric("🛡️ Support",   f"${lv['support']:,.2f}")
    c4.metric("🚧 Resistance",f"${lv['resistance']:,.2f}")
    c5.metric("📊 RSI",       f"{lat['RSI']:.1f}")

    st.markdown("<br/>",unsafe_allow_html=True)

    # ── Signal Banner ─────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="{sig_class}">
        <div class="signal-title" style="color:{sig_color};">SIGNAL: {signal}</div>
        <div style="color:#94a3b8;font-size:0.85rem;margin-top:4px;">
            Score: <b style="color:{sig_color};">{score:+d}</b> &nbsp;|&nbsp;
            TF: <b>{timeframe.upper()}</b> &nbsp;|&nbsp;
            {datetime.now().strftime('%H:%M:%S')}
        </div>
    </div>
    """,unsafe_allow_html=True)

    st.markdown("<br/>",unsafe_allow_html=True)

    # ── Levels + Analysis ─────────────────────────────────────────────────────
    col_a, col_b = st.columns([1,2])

    with col_a:
        st.markdown("#### 🎯 TRADE LEVELS")
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">ENTRY</div>
            <div class="value" style="color:#f0c040;">${lv['entry']:,.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">🛑 STOP LOSS</div>
            <div class="value" style="color:#ef4444;">${lv['sl']:,.2f}</div>
            <div style="font-size:0.78rem;color:#94a3b8;">Distance: ${lv['sl_pips']:.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">✅ TAKE PROFIT 1</div>
            <div class="value" style="color:#22c55e;">${lv['tp1']:,.2f}</div>
            <div style="font-size:0.78rem;color:#94a3b8;">RR: {lv['rr']}:1</div>
        </div>
        <div class="metric-card">
            <div class="label">✅ TAKE PROFIT 2</div>
            <div class="value" style="color:#86efac;">${lv['tp2']:,.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">🏆 TAKE PROFIT 3</div>
            <div class="value" style="color:#4ade80;">${lv['tp3']:,.2f}</div>
        </div>
        """,unsafe_allow_html=True)

    with col_b:
        st.markdown("#### 📡 INDICATOR ANALYSIS")
        for r in reasons:
            st.markdown(f"- {r}")
        st.markdown("<br/>",unsafe_allow_html=True)
        st.markdown("#### 📊 INDICATOR VALUES")
        i1,i2,i3 = st.columns(3)
        i1.metric("RSI",    f"{lat['RSI']:.1f}")
        i1.metric("EMA 20", f"{lat['EMA20']:.2f}")
        i2.metric("MACD",   f"{lat['MACD']:.3f}")
        i2.metric("EMA 50", f"{lat['EMA50']:.2f}")
        i3.metric("Stoch",  f"{lat['StochK']:.1f}")
        i3.metric("EMA 200",f"{lat['EMA200']:.2f}")

    # ── Chart ─────────────────────────────────────────────────────────────────
    st.markdown("#### 📈 CHART")
    st.plotly_chart(build_chart(df, lv, signal, timeframe), use_container_width=True)

    # ── Table ─────────────────────────────────────────────────────────────────
    with st.expander("📋 Recent Candles"):
        disp = df[['Open','High','Low','Close','RSI','MACD','ATR','EMA20','EMA50']].tail(15).round(2)
        st.dataframe(disp, use_container_width=True)

    st.markdown("""
    <div class="footer-bar">
        XAUUSD Analyzer · Streamlit · RSI · MACD · BB · EMA · Stochastic · ATR<br/>
        ⚠️ Not financial advice. Trade at your own risk.
    </div>
    """,unsafe_allow_html=True)

if __name__ == "__main__":
    main()
