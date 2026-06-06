import matplotlib.pyplot as plt
from src.train import train_model
from src.predict import make_predictions
from sklearn.metrics import mean_squared_error
import numpy as np

def main():
    # Train model
    model, X_test, y_test, scaler = train_model()

    # Predict
    predictions, actual = make_predictions(model, X_test, y_test, scaler)

    # Calculate RMSE
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    print("RMSE:", rmse)

    # Plot
    plt.figure(figsize=(10,5))
    plt.plot(actual, label="Actual Price")
    plt.plot(predictions, label="Predicted Price")
    plt.title("Stock Price Prediction (LSTM)")
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.legend()

    plt.savefig("output/prediction_graph.png")
    plt.show()

    # Print sample output
    print("\nSample Predictions:\n")
    for i in range(5):
        print(f"Actual: {actual[i][0]:.2f}, Predicted: {predictions[i][0]:.2f}")

if __name__ == "__main__":
    main()