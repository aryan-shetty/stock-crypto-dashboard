import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings
warnings.filterwarnings("ignore")

# --- Prophet Forecasting ---
def prophet_forecast(df: pd.DataFrame, periods: int = 30) -> pd.DataFrame:
    model = Prophet(daily_seasonality=True, yearly_seasonality=True)
    model.fit(df)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]

# --- LSTM Forecasting ---
def prepare_lstm_data(df: pd.DataFrame, lookback: int = 60):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[["y"]].values)

    # Adjust lookback if not enough data
    lookback = min(lookback, len(scaled) - 1)

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    if len(X) == 0:
        raise ValueError("Not enough data to train LSTM. Try a longer historical period.")
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y, scaler, lookback

def build_lstm_model(lookback: int = 60) -> Sequential:
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model

def lstm_forecast(df: pd.DataFrame, periods: int = 30, lookback: int = 60) -> pd.DataFrame:
    import tensorflow as tf
    tf.keras.backend.clear_session()
    
    X, y, scaler, lookback = prepare_lstm_data(df, lookback)

    model = build_lstm_model(lookback)
    model.fit(X, y, epochs=25, batch_size=16, verbose=0)

    last_sequence = scaler.transform(df[["y"]].values)[-lookback:]
    predictions = []

    current_seq = last_sequence.copy()
    for _ in range(periods):
        input_seq = current_seq[-lookback:].reshape(1, lookback, 1)
        pred = model.predict(input_seq, verbose=0)[0][0]
        predictions.append(pred)
        current_seq = np.append(current_seq, [[pred]], axis=0)

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

    last_date = df["ds"].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods)

    return pd.DataFrame({"ds": future_dates, "yhat": predictions})