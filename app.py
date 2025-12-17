import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft

st.set_page_config(page_title="Signal Denoising (DSP)", layout="wide")

st.title("Signal Denoising using Digital Signal Processing")
st.write(
    "Interactive system for noise reduction in sensor, radar, and defence signals"
)

# ---------------- Sidebar Controls ----------------
st.sidebar.header("Signal Settings")

fs = 500
cutoff = st.sidebar.slider(
    "Cutoff Frequency (Hz)",
    min_value=10,
    max_value=200,
    value=80,
    step=5
)

noise_level = st.sidebar.slider(
    "Noise Level",
    min_value=0.1,
    max_value=1.0,
    value=0.6,
    step=0.1
)

# ---------------- Signal Generation ----------------
t = np.linspace(0, 1, fs)
clean_signal = np.sin(2 * np.pi * 50 * t)
noise = noise_level * np.random.normal(size=fs)
noisy_signal = clean_signal + noise

# ---------------- FFT ----------------
fft_signal = fft(noisy_signal)
freq = np.fft.fftfreq(len(fft_signal), 1/fs)

filtered_fft = fft_signal.copy()
filtered_fft[np.abs(freq) > cutoff] = 0
filtered_signal = np.real(ifft(filtered_fft))

# ---------------- Metrics ----------------
def snr(signal, noise):
    return 10 * np.log10(np.mean(signal**2) / np.mean(noise**2))

snr_before = snr(clean_signal, noisy_signal - clean_signal)
snr_after = snr(clean_signal, filtered_signal - clean_signal)

col1, col2 = st.columns(2)
col1.metric("SNR Before Filtering", f"{snr_before:.2f} dB")
col2.metric("SNR After Filtering", f"{snr_after:.2f} dB")

# ---------------- Visualization ----------------
st.subheader("Signal Comparison")

plt.figure(figsize=(10,4))
plt.plot(t, noisy_signal, label="Noisy Signal", alpha=0.5)
plt.plot(t, filtered_signal, label="Filtered Signal", linewidth=2)
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(alpha=0.3)
st.pyplot(plt)

# ---------------- Defence Context ----------------
st.markdown("---")
st.info(
    "FFT-based signal denoising is widely used in radar, sonar, and defence "
    "communication systems to enhance signal clarity and improve detection accuracy."
)
