import numpy as np
import pandas as pd

np.random.seed(42)

samples = 1200

snr = np.random.uniform(0, 30, samples)
noise_power = np.random.uniform(0.1, 5, samples)
bandwidth = np.random.choice([5, 10, 20], samples)
channel_type = np.random.choice([0, 1, 2], samples)  # AWGN, Rayleigh, Rician

quality = []
for s in snr:
    if s >= 20:
        quality.append("Good")
    elif s >= 10:
        quality.append("Moderate")
    else:
        quality.append("Poor")

df = pd.DataFrame({
    "SNR": snr,
    "Noise_Power": noise_power,
    "Bandwidth": bandwidth,
    "Channel_Type": channel_type,
    "Quality": quality
})

df.to_csv("data/signal_data.csv", index=False)
print("Dataset created successfully")
