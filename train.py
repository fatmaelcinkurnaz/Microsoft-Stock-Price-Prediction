
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Configuration

DATA_PATH = Path("data/Microsoft_Data.csv")

SEQ_LEN = 60
HIDDEN_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
TRAIN_RATIO = 0.8
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# Load and preprocess data


df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values("Date").reset_index(drop=True)

df = df[["Date", "Close"]].dropna()

prices = df["Close"].values.reshape(-1, 1)
dates = df["Date"].values

split_index = int(len(prices) * TRAIN_RATIO)

scaler = MinMaxScaler()

# Fit scaler only on training data
scaler.fit(prices[:split_index])

scaled_prices = scaler.transform(prices)


# Create sequences


def create_sequences(data, seq_len):
    X, y, target_indices = [], [], []

    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i])
        target_indices.append(i)

    return (
        np.array(X),
        np.array(y),
        np.array(target_indices)
    )


X_all, y_all, target_indices = create_sequences(
    scaled_prices, SEQ_LEN
)

train_mask = target_indices < split_index
test_mask = target_indices >= split_index

X_train = X_all[train_mask]
y_train = y_all[train_mask]

X_test = X_all[test_mask]
y_test = y_all[test_mask]

test_dates = dates[target_indices[test_mask]]

train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# LSTM Model


class LSTMModel(nn.Module):

    def __init__(self, hidden_size=128):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


model = LSTMModel(HIDDEN_SIZE).to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Train Model


for epoch in range(1, EPOCHS + 1):

    model.train()
    total_loss = 0

    for xb, yb in train_loader:

        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        predictions = model(xb)
        loss = criterion(predictions, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch}/{EPOCHS} "
        f"- Training Loss: {avg_loss:.6f}"
    )


# Evaluate Model


model.eval()

with torch.no_grad():

    X_test_tensor = torch.tensor(
        X_test, dtype=torch.float32
    ).to(device)

    predictions = model(X_test_tensor).cpu().numpy()


predictions = scaler.inverse_transform(predictions)
actual_prices = scaler.inverse_transform(y_test)

rmse = np.sqrt(
    mean_squared_error(actual_prices, predictions)
)

mae = mean_absolute_error(
    actual_prices, predictions
)

print("\nTest Results")
print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")



# Visualization


plt.figure(figsize=(14, 7))

plt.plot(
    test_dates,
    actual_prices.flatten(),
    label="Actual Closing Price"
)

plt.plot(
    test_dates,
    predictions.flatten(),
    label="Predicted Closing Price"
)

plt.xlabel("Date")
plt.ylabel("Stock Price (USD)")
plt.title("Microsoft Stock Price Prediction - LSTM")

plt.legend()
plt.tight_layout()

Path("outputs").mkdir(exist_ok=True)

plt.savefig(
    "outputs/test_predictions.png",
    dpi=300
)

plt.show()
