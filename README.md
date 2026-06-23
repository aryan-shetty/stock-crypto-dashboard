# 📈 Stock & Crypto Analytics Dashboard

A real-time analytics dashboard for stocks and cryptocurrencies with AI-powered price forecasting using Prophet and LSTM models.

## 🚀 Features

- Toggle between Stocks and Crypto analysis
- Real-time price data via yfinance (stocks) and CoinGecko API (crypto)
- Interactive historical price charts with Plotly
- Price forecasting with Facebook Prophet and LSTM neural networks
- Key metrics: current price, market cap, 52W high/low, 24h change, ATH
- Adjustable forecast horizon (7–90 days) and historical period (3mo–2y)

## 🛠️ Tech Stack

- **Data Sources:** yfinance, CoinGecko API
- **Forecasting:** Facebook Prophet, LSTM (Keras/TensorFlow)
- **Visualization:** Plotly
- **Frontend:** Streamlit
- **Libraries:** pandas, numpy, scikit-learn

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/aryan-shetty/stock-crypto-dashboard.git
cd stock-crypto-dashboard
```

### 2. Create and activate virtual environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## 📁 Project Structure
```
stock-crypto-dashboard/
├── app.py            # Main Streamlit app
├── data.py           # Data fetching (yfinance + CoinGecko)
├── forecasting.py    # Prophet + LSTM forecasting models
├── requirements.txt
└── README.md
```

## 🔍 How It Works

1. Select asset type (Stocks or Crypto) and enter a ticker/symbol
2. Historical price data is fetched in real-time from yfinance or CoinGecko
3. Prophet model fits a trend + seasonality decomposition to forecast future prices
4. LSTM model trains a two-layer neural network on scaled price sequences to predict future values
5. Both forecasts are visualized alongside historical data with interactive Plotly charts