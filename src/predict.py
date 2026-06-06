import numpy as np

def make_predictions(model, X_test, y_test, scaler):
    predictions = model.predict(X_test)

    predictions = scaler.inverse_transform(predictions)
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1,1))

    return predictions, y_test_actual