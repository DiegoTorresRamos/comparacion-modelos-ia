import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Dense
from tensorflow.keras.metrics import MeanSquaredError
import os

def load_and_preprocess_data(file_path, sequence_length=72):
    df = pd.read_csv(file_path)
    df = df.drop(columns=["Date Time"])
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df)
    target_index = df.columns.get_loc("T (degC)")

    X, y = [], []
    for i in range(len(scaled_data) - sequence_length):
        X.append(scaled_data[i:i + sequence_length])
        y.append(scaled_data[i + sequence_length][target_index])
    return train_test_split(np.array(X), np.array(y), test_size=0.2, random_state=42)

def build_model(model_type, input_shape):
    model = Sequential()
    if model_type == 'RNN':
        model.add(SimpleRNN(64, input_shape=input_shape))
    elif model_type == 'LSTM':
        model.add(LSTM(64, input_shape=input_shape))
    elif model_type == 'GRU':
        model.add(GRU(64, input_shape=input_shape))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse', metrics=[MeanSquaredError()])
    return model

def train_and_evaluate(model_type, X_train, X_test, y_train, y_test, results_dir):
    model = build_model(model_type, (X_train.shape[1], X_train.shape[2]))
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        verbose=0
    )
    mse = model.evaluate(X_test, y_test, verbose=0)[1]

    df_hist = pd.DataFrame(history.history)
    df_hist.to_csv(os.path.join(results_dir, f"{model_type}_mse_history.csv"), index=False)

    return mse, df_hist, model

def plot_mse_histories(histories):
    plt.figure(figsize=(10, 6))
    for model_type, hist_df in histories.items():
        plt.plot(hist_df["val_mean_squared_error"], label=f"{model_type} (val)", linewidth=2)
        plt.plot(hist_df["mean_squared_error"], linestyle='--', label=f"{model_type} (train)")
    plt.title("Evolución del MSE por época")
    plt.xlabel("Época")
    plt.ylabel("Error Cuadrático Medio (MSE)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_predictions(model_type, model, X_test, y_test, scaler, target_index, num_predictions=200):
    y_pred = model.predict(X_test)
    
    dummy_input = np.zeros((len(y_test), scaler.mean_.shape[0]))
    dummy_input[:, target_index] = y_test
    y_test_inv = scaler.inverse_transform(dummy_input)[:, target_index]

    dummy_input[:, target_index] = y_pred.flatten()
    y_pred_inv = scaler.inverse_transform(dummy_input)[:, target_index]

    plt.figure(figsize=(12, 6))
    plt.plot(y_test_inv[:num_predictions], label="Real", linewidth=2)
    plt.plot(y_pred_inv[:num_predictions], label="Predicción", linestyle="--")
    plt.title(f"Predicción vs Real - {model_type}")
    plt.xlabel("Índice de muestra")
    plt.ylabel("Temperatura (°C)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main():
    file_path = r"\jena_climate_2009_2016.csv" #aqui va tu ruta donde se encuentre el archivo y jena_climate buscarlo en internet
    results_dir = "resultados_mse"
    os.makedirs(results_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_preprocess_data(file_path)

    resultados = {}
    histories = {}

    df = pd.read_csv(file_path)
    df = df.drop(columns=["Date Time"])
    scaler = StandardScaler().fit(df)
    target_index = df.columns.get_loc("T (degC)")

    for model_type in ['RNN', 'LSTM', 'GRU']:
        mse, hist_df, model = train_and_evaluate(model_type, X_train, X_test, y_train, y_test, results_dir)
        resultados[model_type] = mse
        histories[model_type] = hist_df
        print(f"{model_type} - MSE final en test: {mse:.5f}")
        plot_predictions(model_type, model, X_test, y_test, scaler, target_index)


    plt.figure(figsize=(8, 5))
    plt.bar(resultados.keys(), resultados.values(), color=['skyblue', 'lightgreen', 'salmon'])
    plt.title("Comparación de MSE: RNN vs LSTM vs GRU")
    plt.ylabel("Error Cuadrático Medio (MSE)")
    plt.grid(axis='y')
    plt.tight_layout()
    plt.show()

    plot_mse_histories(histories)

    resumen_df = pd.DataFrame(list(resultados.items()), columns=["Modelo", "MSE_Test"])
    resumen_df.to_csv(os.path.join(results_dir, "resumen_mse.csv"), index=False)

if __name__ == "__main__":
    main()
