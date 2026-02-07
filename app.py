import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import joblib

# Load trained ML model
model = joblib.load("models/random_forest_model.pkl")

st.title("Signal Quality Prediction with BER Analysis")

# User Inputs
snr_input = st.slider("SNR (dB)", 0.0, 30.0, 15.0)
noise_power = st.slider("Noise Power", 0.1, 5.0, 1.0)
bandwidth = st.selectbox("Bandwidth (MHz)", [5, 10, 20])
channel = st.selectbox("Channel Type", ["AWGN", "Rayleigh", "Rician"])

channel_map = {"AWGN": 0, "Rayleigh": 1, "Rician": 2}

# Time axis
fs = 500
t = np.linspace(0, 1, fs)

# Generate analog signal
analog_signal = np.sin(2 * np.pi * 5 * t)

# Convert to digital (threshold detection)
digital_input = np.where(analog_signal >= 0, 1, 0)

# Function to calculate BER
def calculate_ber(original_bits, received_bits):
    return np.sum(original_bits != received_bits) / len(original_bits)

# ML Prediction
input_data = np.array([[snr_input, noise_power, bandwidth, channel_map[channel]]])

if st.button("Predict, Analyze BER & Visualize"):

    # Noise addition
    noise = np.random.normal(0, noise_power, fs)
    analog_noisy = analog_signal + noise
    digital_received = np.where(analog_noisy >= 0, 1, 0)

    # BER calculation
    ber_value = calculate_ber(digital_input, digital_received)

    # ML Prediction
    prediction = model.predict(input_data)
    label_map = {0: "Good", 1: "Moderate", 2: "Poor"}

    st.subheader("Predicted Signal Quality")
    st.success(label_map[prediction[0]])

    st.subheader("Bit Error Rate (BER)")
    st.write(f"BER = {ber_value:.5f}")

    # Plot Analog & Digital Signals
    fig1, ax1 = plt.subplots(2, 2, figsize=(10, 6))

    ax1[0, 0].plot(t, analog_signal)
    ax1[0, 0].set_title("Analog Input Signal")

    ax1[0, 1].plot(t, analog_noisy)
    ax1[0, 1].set_title("Analog Noisy Signal")

    ax1[1, 0].step(t, digital_input, where='post')
    ax1[1, 0].set_title("Digital Input Signal")

    ax1[1, 1].step(t, digital_received, where='post')
    ax1[1, 1].set_title("Digital Received Signal")

    for ax in ax1.flat:
        ax.set_xlabel("Time")
        ax.set_ylabel("Amplitude")

    plt.tight_layout()
    st.pyplot(fig1)

    # BER vs SNR plot
    snr_range = np.arange(0, 31, 2)
    ber_list = []

    for snr in snr_range:
        noise_std = 1 / (10 ** (snr / 20))
        noise_temp = np.random.normal(0, noise_std, fs)
        noisy_temp = analog_signal + noise_temp
        digital_temp = np.where(noisy_temp >= 0, 1, 0)
        ber_list.append(calculate_ber(digital_input, digital_temp))

    fig2, ax2 = plt.subplots()
    ax2.semilogy(snr_range, ber_list, marker='o')
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("Bit Error Rate (BER)")
    ax2.set_title("BER vs SNR Performance Curve")
    ax2.grid(True)

    st.pyplot(fig2)
