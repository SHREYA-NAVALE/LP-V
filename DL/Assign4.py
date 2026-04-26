# Recurrent neural network (RNN) Use the Google stock prices dataset and design a time series 
# analysis and prediction system using RNN. 

# pip3 install tensorflow numpy pandas matplotlib scikit-learn

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("google_stock.csv")

# Use 'Open' price
dataset = data['Open'].values.reshape(-1,1)

# Normalize
scaler = MinMaxScaler()
dataset_scaled = scaler.fit_transform(dataset)

# Create sequences
X = []
y = []

for i in range(60, len(dataset_scaled)):
    X.append(dataset_scaled[i-60:i, 0])
    y.append(dataset_scaled[i, 0])

X, y = np.array(X), np.array(y)

# Reshape for RNN
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Build RNN model
model = keras.Sequential([
    keras.layers.SimpleRNN(50, return_sequences=True, input_shape=(60,1)),
    keras.layers.SimpleRNN(50),
    keras.layers.Dense(1)
])

# Compile
model.compile(optimizer='adam', loss='mean_squared_error')

# Train
model.fit(X_train, y_train, epochs=10, batch_size=32)

# Predict
predicted = model.predict(X_test)
predicted = scaler.inverse_transform(predicted)

# Plot
plt.plot(scaler.inverse_transform(y_test.reshape(-1,1)), label="Actual")
plt.plot(predicted, label="Predicted")
plt.legend()
plt.show()