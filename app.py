"""FFT-based signal denoising demo.

Run:  py -3.11 -m streamlit run app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.fft import fft, fftfreq, ifft

st.set_page_config(page_title="Signal Denoising (DSP)", layout="wide")

st.title("Signal Denoising using Digital Signal Processing")
st.write(
    "Interactive system for noise reduction in sensor, radar, and defence signals"
)

# ---------------------------------------------------------------- controls ---
st.sidebar.header("Signal Settings")

FS = 500            # sampling rate, Hz
DURATION = 1.0      # seconds
N = int(FS * DURATION)

signal_freq = st.sidebar.slider("Signal Frequency (Hz)", 5, 120, 50, 5)
cutoff = st.sidebar.slider("Cutoff Frequency (Hz)", 10, 200, 80, 5)
noise_level = st.sidebar.slider("Noise Level", 0.1, 1.0, 0.6, 0.1)
seed = st.sidebar.number_input("Random seed", 0, 9999, 42, 1)

if cutoff < signal_freq:
    st.sidebar.warning(
        f"Cutoff ({cutoff} Hz) is below the signal ({signal_freq} Hz) - "
        "the filter will remove the signal itself."
    )

if signal_freq > FS / 2:
    st.sidebar.error(f"Above the {FS / 2:.0f} Hz Nyquist limit; it will alias.")

# ------------------------------------------------------ signal generation ---
# The original drew fresh np.random noise on every rerun, so the SNR numbers
# jumped every time any slider moved and two runs were never comparable.
# Seeding makes the experiment reproducible.
rng = np.random.default_rng(seed)

# t used to be linspace(0, 1, fs), which puts fs samples across 1 second but
# with endpoint=True the spacing is 1/(fs-1), not 1/fs -- so the frequency axis
# was subtly wrong. endpoint=False makes the sample spacing exactly 1/fs.
t = np.linspace(0, DURATION, N, endpoint=False)

clean_signal = np.sin(2 * np.pi * signal_freq * t)
noise = noise_level * rng.normal(size=N)
noisy_signal = clean_signal + noise

# ---------------------------------------------------------- FFT filtering ---
spectrum = fft(noisy_signal)
freq = fftfreq(N, 1 / FS)

filtered_spectrum = spectrum.copy()
filtered_spectrum[np.abs(freq) > cutoff] = 0
filtered_signal = np.real(ifft(filtered_spectrum))


def snr_db(reference, error):
    """Signal-to-noise ratio in dB, guarding against a zero-power error term."""
    error_power = np.mean(error ** 2)
    if error_power <= 0:
        return float("inf")
    return 10 * np.log10(np.mean(reference ** 2) / error_power)


snr_before = snr_db(clean_signal, noisy_signal - clean_signal)
snr_after = snr_db(clean_signal, filtered_signal - clean_signal)

c1, c2, c3 = st.columns(3)
c1.metric("SNR Before Filtering", f"{snr_before:.2f} dB")
c2.metric("SNR After Filtering", f"{snr_after:.2f} dB")
c3.metric("Improvement", f"{snr_after - snr_before:+.2f} dB")

# --------------------------------------------------------------- plotting ---
# Explicit figures instead of the global pyplot state, which accumulated axes
# across Streamlit reruns.
st.subheader("Signal Comparison")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, noisy_signal, label="Noisy Signal", alpha=0.45, linewidth=1)
ax.plot(t, filtered_signal, label="Filtered Signal", linewidth=2)
ax.plot(t, clean_signal, label="Original Clean Signal", linewidth=1,
        linestyle="--", alpha=0.8)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)
st.pyplot(fig)
plt.close(fig)

st.subheader("Frequency Spectrum")
half = N // 2
fig2, ax2 = plt.subplots(figsize=(10, 3.2))
ax2.plot(freq[:half], np.abs(spectrum[:half]), label="Noisy", alpha=0.6,
         linewidth=1)
ax2.plot(freq[:half], np.abs(filtered_spectrum[:half]), label="Filtered",
         linewidth=1.6)
ax2.axvline(cutoff, color="red", linestyle="--", linewidth=1,
            label=f"Cutoff {cutoff} Hz")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Magnitude")
ax2.legend()
ax2.grid(alpha=0.3)
st.pyplot(fig2)
plt.close(fig2)

st.markdown("---")
st.info(
    "FFT-based signal denoising is widely used in radar, sonar, and defence "
    "communication systems to enhance signal clarity and improve detection "
    "accuracy."
)
