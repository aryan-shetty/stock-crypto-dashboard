import yfinance as yf
import requests
import pandas as pd

# --- Stocks ---
def get_stock_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, auto_adjust=True)
    df = df[["Close"]].reset_index()
    df.columns = ["ds", "y"]
    df["ds"] = pd.to_datetime(df["ds"]).dt.tz_localize(None)
    return df.dropna().reset_index(drop=True)

def get_stock_info(ticker: str) -> dict:
    stock = yf.Ticker(ticker)
    info = stock.info
    return {
        "name": info.get("longName", ticker),
        "current_price": info.get("currentPrice", "N/A"),
        "market_cap": info.get("marketCap", "N/A"),
        "sector": info.get("sector", "N/A"),
        "52w_high": info.get("fiftyTwoWeekHigh", "N/A"),
        "52w_low": info.get("fiftyTwoWeekLow", "N/A"),
    }

# --- Crypto ---
COINGECKO_BASE = "https://api.coingecko.com/api/v3"

CRYPTO_IDS = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "BNB": "binancecoin",
    "XRP": "ripple",
    "ADA": "cardano",
    "DOGE": "dogecoin",
}

def get_crypto_data(symbol: str, days: int = 365) -> pd.DataFrame:
    coin_id = CRYPTO_IDS.get(symbol.upper(), symbol.lower())
    url = f"{COINGECKO_BASE}/coins/{coin_id}/market_chart"
    params = {"vs_currency": "usd", "days": days, "interval": "daily"}
    response = requests.get(url, params=params)
    data = response.json()
    prices = data.get("prices", [])
    df = pd.DataFrame(prices, columns=["timestamp", "y"])
    df["ds"] = pd.to_datetime(df["timestamp"], unit="ms").dt.tz_localize(None)
    df = df[["ds", "y"]].dropna().reset_index(drop=True)
    return df

def get_crypto_info(symbol: str) -> dict:
    coin_id = CRYPTO_IDS.get(symbol.upper(), symbol.lower())
    url = f"{COINGECKO_BASE}/coins/{coin_id}"
    response = requests.get(url)
    data = response.json()
    market = data.get("market_data", {})
    return {
        "name": data.get("name", symbol),
        "current_price": market.get("current_price", {}).get("usd", "N/A"),
        "market_cap": market.get("market_cap", {}).get("usd", "N/A"),
        "24h_change": market.get("price_change_percentage_24h", "N/A"),
        "ath": market.get("ath", {}).get("usd", "N/A"),
    }