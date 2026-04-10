"""
===============================================================
📈 LSTM-Based Stock Price Prediction
===============================================================
This script downloads historical stock data from Yahoo Finance,
preprocesses it, trains an LSTM model, evaluates performance,
and visualizes predictions.

Author: Keerthi Raja T.M
Date: 2026
===============================================================
"""

# =========================
# 1. Import Required Libraries
# =========================
import os
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================
# 2. Suppress Warnings
# =========================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TensorFlow logs
warnings.filterwarnings("ignore")        # Suppress other warnings
np.random.seed(42)

# =========================
# 3. Configuration Parameters
# =========================
TICKER = "TSLA"          # Change to any stock symbol (e.g., AAPL, INFY.NS)
START_DATE = "2015-01-01"
END_DATE = "2025-01-01"
LOOK_BACK = 60           # Number of past days used for prediction
EPOCHS = 10
BATCH_SIZE = 32

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "lstm_stock_model.keras")
PLOT_PATH = os.path.join(OUTPUT_DIR, "prediction_plot.png")
HISTORY_PLOT_PATH = os.path.join(OUTPUT_DIR, "training_history.png")
METRICS_PATH = os.path.join(OUTPUT_DIR, "model_metrics.csv")

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 4. Download Stock Data
# =========================
print("📥 Downloading stock data...")
data = yf.download(TICKER, start=START_DATE, end=END_DATE, progress=False)

if data.empty:
    raise ValueError("❌ No data downloaded. Check the ticker symbol or internet connection.")

# Use only the 'Close' price
data = data[['Close']]

# Handle missing values
data.ffill(inplace=True)

# Save dataset
csv_path = os.path.join(DATA_DIR, f"{TICKER}_data.csv")
data.to_csv(csv_path)
print(f"✅ Dataset saved to: {csv_path}")

# =========================
# 5. Data Scaling
# =========================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data.values)

# =========================
# 6. Train-Test Split
# =========================
train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size - LOOK_BACK:]

# =========================
# 7. Create Time-Series Sequences
# =========================
def create_sequences(dataset, look_back):
    X, y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i - look_back:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

X_train, y_train = create_sequences(train_data, LOOK_BACK)
X_test, y_test = create_sequences(test_data, LOOK_BACK)

# Reshape for LSTM: [samples, time_steps, features]
X_train = X_train.reshape((X_train.shape[0], LOOK_BACK, 1))
X_test = X_test.reshape((X_test.shape[0], LOOK_BACK, 1))

print(f"✅ Training samples: {X_train.shape[0]}")
print(f"✅ Testing samples : {X_test.shape[0]}")

# =========================
# 8. Build the LSTM Model
# =========================
print("🧠 Building the LSTM model...")

model = Sequential([
    Input(shape=(LOOK_BACK, 1)),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(64, return_sequences=False),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

# =========================
# 9. Train the Model
# =========================
print("🏋️ Training the model...")

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

print(f"✅ Best model saved to: {MODEL_PATH}")

# =========================
# 10. Make Predictions
# =========================
print("🔮 Making predictions...")

train_predictions = model.predict(X_train, verbose=0)
test_predictions = model.predict(X_test, verbose=0)

# Inverse scaling
train_predictions = scaler.inverse_transform(train_predictions)
test_predictions = scaler.inverse_transform(test_predictions)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# =========================
# 11. Evaluate Model Performance
# =========================
rmse = math.sqrt(mean_squared_error(y_test_actual, test_predictions))
mae = mean_absolute_error(y_test_actual, test_predictions)
mse = mean_squared_error(y_test_actual, test_predictions)

print("\n📊 Model Evaluation Metrics:")
print(f"RMSE: {rmse:.4f}")
print(f"MAE : {mae:.4f}")
print(f"MSE : {mse:.4f}")

# Save metrics
metrics_df = pd.DataFrame({
    "Metric": ["RMSE", "MAE", "MSE"],
    "Value": [rmse, mae, mse]
})
metrics_df.to_csv(METRICS_PATH, index=False)
print(f"✅ Metrics saved to: {METRICS_PATH}")

# =========================
# 12. Visualization: Actual vs Predicted Prices
# =========================
print("📈 Generating prediction plot...")

train = data.iloc[:train_size]
valid = data.iloc[train_size:].copy()
valid['Predictions'] = test_predictions

plt.figure(figsize=(14, 6))
plt.plot(train.index, train['Close'], label='Training Data')
plt.plot(valid.index, valid['Close'], label='Actual Prices')
plt.plot(valid.index, valid['Predictions'], label='Predicted Prices')
plt.title(f'{TICKER} Stock Price Prediction using LSTM')
plt.xlabel('Date')
plt.ylabel('Stock Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(PLOT_PATH)
plt.show()

print(f"✅ Prediction plot saved to: {PLOT_PATH}")

# =========================
# 13. Visualization: Training History
# =========================
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Training History')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(HISTORY_PLOT_PATH)
plt.show()

print(f"✅ Training history plot saved to: {HISTORY_PLOT_PATH}")

# =========================
# 14. Predict Next Day Price
# =========================
print("📅 Predicting next day's closing price...")

last_60_days = scaled_data[-LOOK_BACK:]
last_60_days = last_60_days.reshape((1, LOOK_BACK, 1))

next_day_prediction = model.predict(last_60_days, verbose=0)
next_day_price = scaler.inverse_transform(next_day_prediction)

print(f"📌 Predicted next day closing price for {TICKER}: ${next_day_price[0][0]:.2f}")

# =========================
# 15. Completion Message
# =========================
print("\n🎉 Project execution completed successfully!")