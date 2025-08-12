# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import yfinance as yf

# Step 2: Load Stock Data
# You can change "AAPL" to any stock ticker you want (e.g., "GOOG", "MSFT", "TSLA")
df = yf.download("AAPL", start="2015-01-01", end="2024-12-31")

# Step 3: Prepare the Data
df = df[["Close"]]  # Use only the 'Close' price
future_days = 30    # Predict 30 days into the future
df["Prediction"] = df[["Close"]].shift(-future_days)

# Step 4: Create Features and Labels
X = np.array(df.drop(["Prediction"], axis=1))[:-future_days]
y = np.array(df["Prediction"])[:-future_days]

# Step 5: Split the Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 6: Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Model Accuracy
confidence = model.score(X_test, y_test)
print(f"Model Confidence: {confidence:.4f}")

# Step 8: Predict Future Prices
X_future = df.drop(["Prediction"], axis=1)[-future_days:]
predictions = model.predict(X_future)

# Step 9: Visualize the Results
plt.figure(figsize=(12,6))
plt.plot(np.arange(future_days), predictions, label="Predicted Prices", color="blue")
plt.plot(np.arange(future_days), df["Close"][-future_days:].values, label="Actual Prices", color="red")
plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.title("Stock Price Prediction vs Actual")
plt.legend()
plt.grid(True)
plt.show()
