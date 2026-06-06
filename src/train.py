from src.data_preprocessing import load_data, preprocess_data
from src.model import build_lstm_model

def train_model():
    data = load_data()

    X, y, scaler = preprocess_data(data)

    split = int(0.8 * len(X))

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = build_lstm_model((X.shape[1], 1))

    model.fit(X_train, y_train, epochs=10, batch_size=32)

    return model, X_test, y_test, scaler