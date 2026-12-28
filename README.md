# Microsoft Stock Price Prediction Using Deep Learning

A PyTorch-based deep learning project focused on stock price prediction using historical Microsoft (MSFT) market data.

## Project Background

This project originated during my AI internship at **Microsoft Turkey Office (December 2024 – September 2025)** as part of the AI Innovators program.

The project explored the application of artificial intelligence and machine learning techniques to financial time-series data, with the objective of developing a model capable of learning patterns from historical stock prices.

## Objectives

- Explore AI and machine learning approaches for financial forecasting.
- Collect and preprocess historical stock market data.
- Develop a deep learning model using PyTorch.
- Analyze temporal patterns in historical stock prices.
- Evaluate model predictions and explore potential improvements.

## Methodology

The project uses a Long Short-Term Memory (LSTM) neural network to model sequential patterns in historical Microsoft stock prices.

The implementation includes:

1. Historical stock data collection and preprocessing.
2. Data normalization using MinMaxScaler.
3. Creation of sequential input samples using a 60-day lookback window.
4. LSTM model development with PyTorch.
5. Model training and prediction.
6. Evaluation using regression metrics.

## Technologies

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Repository Structure

```text
Microsoft-Stock-Price-Prediction/
│
├── data/
│   └── Microsoft_Data.csv
│
├── outputs/
│   └── test_predictions.png
│
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Running the Project

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the training script:

```bash
python train.py
```

## Dataset

The project uses historical Microsoft stock market data. The dataset is stored locally in the `data/` directory and is not included in this repository.

## Notes

The current GitHub version organizes and improves the original internship project for reproducibility. It uses a chronological training and testing split to provide a more appropriate evaluation of model performance.

This project is an educational exploration of deep learning in financial time-series forecasting. Its predictions should not be interpreted as investment recommendations.