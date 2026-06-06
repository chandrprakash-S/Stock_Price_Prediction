import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf

def load_data(ticker="AAPL"):
    df = yf.download(ticker, start="2015-01-01", end="2024-01-01")
    return df[['Close']]

def preprocess_data(data, window_size=60):
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled_data = scaler.fit_transform(data)

    X, y = [], []

    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i-window_size:i, 0])
        y.append(scaled_data[i, 0])

    X, y = np.array(X), np.array(y)

    # Reshape for LSTM
    X = X.reshape(X.shape[0], X.shape[1], 1)

    return X, y, scaler