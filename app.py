import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from data import get_stock_data, get_stock_info, get_crypto_data, get_crypto_info, CRYPTO_IDS
from forecasting import prophet_forecast, lstm_forecast

st.set_page_config(page_title="Stock & Crypto Dashboard", page_icon="📈", layout="wide")

st.title("📈 Stock & Crypto Analytics Dashboard")
st.caption("Real-time data with Prophet and LSTM forecasting")

# --- Sidebar ---
st.sidebar.header("⚙️ Settings")
asset_type = st.sidebar.radio("Asset Type", ["Stocks", "Crypto"])
forecast_model = st.sidebar.selectbox("Forecast Model", ["Prophet", "LSTM", "Both"])
forecast_days = st.sidebar.slider("Forecast Days", 7, 90, 30)
if asset_type == "Stocks":
    period = st.sidebar.selectbox("Historical Period", ["3mo", "6mo", "1y", "2y"], index=2)
else:
    period = st.sidebar.selectbox("Historical Period", ["3mo", "6mo", "1y"], index=2)

if asset_type == "Stocks":
    ticker = st.sidebar.text_input("Stock Ticker", value="AAPL").upper()
else:
    ticker = st.sidebar.selectbox("Crypto Symbol", list(CRYPTO_IDS.keys()))
    st.sidebar.info("ℹ️ Crypto data is capped at 1 year due to free API limits.")

run = st.sidebar.button("🚀 Analyze")

if run:
    with st.spinner("Fetching data..."):
        if asset_type == "Stocks":
            df = get_stock_data(ticker, period=period)
            info = get_stock_info(ticker)
        else:
            days_map = {"3mo": 90, "6mo": 180, "1y": 365, "2y": 730}  # CoinGecko free tier caps at 365 days
            df = get_crypto_data(ticker, days=days_map[period])
            info = get_crypto_info(ticker)

    # --- Metrics ---
    st.subheader(f"{info['name']} — Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price", f"${info['current_price']:,}" if isinstance(info['current_price'], (int, float)) else info['current_price'])
    col2.metric("Market Cap", f"${info['market_cap']:,}" if isinstance(info['market_cap'], (int, float)) else info['market_cap'])

    if asset_type == "Stocks":
        col3.metric("52W High", f"${info['52w_high']}")
        col4.metric("52W Low", f"${info['52w_low']}")
    else:
        col3.metric("24h Change", f"{info['24h_change']:.2f}%" if isinstance(info['24h_change'], float) else info['24h_change'])
        col4.metric("All Time High", f"${info['ath']:,}" if isinstance(info['ath'], (int, float)) else info['ath'])

    # --- Historical Chart ---
    st.subheader("📊 Historical Price")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["ds"], y=df["y"], mode="lines", name="Price", line=dict(color="#00b4d8")))
    fig.update_layout(xaxis_title="Date", yaxis_title="Price (USD)", hovermode="x unified", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # --- Forecasting ---
    st.subheader(f"🔮 Forecast — Next {forecast_days} Days")

    if forecast_model in ["Prophet", "Both"]:
        with st.spinner("Running Prophet forecast..."):
            prophet_pred = prophet_forecast(df, periods=forecast_days)

        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=df["ds"], y=df["y"], mode="lines", name="Historical", line=dict(color="#00b4d8")))
        fig_p.add_trace(go.Scatter(x=prophet_pred["ds"], y=prophet_pred["yhat"], mode="lines", name="Prophet Forecast", line=dict(color="#f77f00")))
        fig_p.add_trace(go.Scatter(
            x=pd.concat([prophet_pred["ds"], prophet_pred["ds"][::-1]]),
            y=pd.concat([prophet_pred["yhat_upper"], prophet_pred["yhat_lower"][::-1]]),
            fill="toself", fillcolor="rgba(247,127,0,0.1)", line=dict(color="rgba(255,255,255,0)"),
            name="Confidence Interval"
        ))
        fig_p.update_layout(xaxis_title="Date", yaxis_title="Price (USD)", hovermode="x unified", height=400)
        st.markdown("**Prophet Model**")
        st.plotly_chart(fig_p, use_container_width=True)

    if forecast_model in ["LSTM", "Both"]:
        with st.spinner("Training LSTM model... (this takes ~30 seconds)"):
            lstm_pred = lstm_forecast(df, periods=forecast_days)

        fig_l = go.Figure()
        fig_l.add_trace(go.Scatter(x=df["ds"], y=df["y"], mode="lines", name="Historical", line=dict(color="#00b4d8")))
        fig_l.add_trace(go.Scatter(x=lstm_pred["ds"], y=lstm_pred["yhat"], mode="lines", name="LSTM Forecast", line=dict(color="#9b5de5")))
        fig_l.update_layout(xaxis_title="Date", yaxis_title="Price (USD)", hovermode="x unified", height=400)
        st.markdown("**LSTM Model**")
        st.plotly_chart(fig_l, use_container_width=True)

    st.success("Analysis complete!")