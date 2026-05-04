"""
EEC 284 Assignment 3 Problem 2
TFO Signal Analysis
Author: Anusheel Nand
Instructions:
  - Complete all "TODO" sections
  - Do not modify function signatures
  - Submit this file with all functions completed and working
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, spectrogram, find_peaks
from scipy.fft import fft, fftfreq

def estimate_carrier_frequencies(signal, Fs):
    """
    FFT to find two dominant carrier frequencies
    Inputs:
        signal - 1D signal from any detector
        Fs - sampling rate in Hz
    Output:
        f1 - estimated carrier frequency 1
        f2 - estimated carrier frequency 2
    """
    samples = signal[0]
    win = np.hamming(len(samples)) 

    signal_fft = fft(samples*win)
    f = fftfreq(len(samples), 1/Fs)

    f = f[:len(samples)//2]
    mag = np.abs(signal_fft[:len(samples)//2])

    # Peak finding aided by Claude Opus 4.7
    peaks, properties = find_peaks(mag, distance=35) # Distance value from trial and error 
    heights = mag[peaks]
    idxs = np.argsort(heights)
    f1_idx = idxs[-1]
    f2_idx = idxs[-2]
    f1 = f[peaks[f1_idx]]
    f2 = f[peaks[f2_idx]]

    return f1, f2

def iq_demodulate(signal, fc, Fs):
    """
    Perform I/Q demodulation of input signal
    Inputs:
        signal - 1D signal to demodulate
        fc - carrier frequency to demodulate
        Fs - sampling rate
    Output:
        demod - demodulated signal envelope via sqrt(I^2 + Q^2)
    """

    # Implementation of demodulator from lectore
    # I^2 + Q^2 = (a^2 / 4 )

    samples = signal[0]
    t = np.arange(len(samples)) / Fs

    local_ref = np.cos(2*np.pi*fc * t)
    local_ref_shift = np.cos(2*np.pi*fc * t + np.pi/2)

    i_mix = samples * local_ref
    q_mix = samples * local_ref_shift

    I = lowpass_filter(i_mix, 15, Fs)
    Q = lowpass_filter(q_mix, 15, Fs)
    
    return np.sqrt(I**2 + Q**2)
    

def lowpass_filter(data, cutoff, Fs):
    """
    Apply low-pass filtering for I/Q demodulation
    Inputs:
        data   - 1D signal to demodulate
        cutoff - Cutoff frequency for low-pass in Hz (use 15Hz here)
        Fs     - Sampling rate in Hz
    Output:
        filtered - Filtered version of input
    """
    b, a = butter(N=4, Wn=cutoff, btype="lowpass", fs=Fs)
    filtered = filtfilt(b, a, data)
    return filtered
    

def plot_spectrogram(signal, Fs, window_sec, overlap):
    """
    Plot spectrogram of input 1D signal
    Requirements:
      - Frequency on x-axis, time on y-axis
      - Spectrum type: 'power'
      - X-axis limit: [0, 5] Hz
    Inputs:
      signal      - A 1D signal
      Fs          - Sampling frequency (e.g., 80 Hz after downsampling)
      window_sec  - Window size in seconds (e.g., 60)
      overlap     - Fractional overlap (e.g., 0.5)
    """
    # Based on examples at 
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.spectrogram.html

    window_length = int(window_sec * Fs)
    window_overlap = int(overlap * window_length)

    f, t, Sxx = spectrogram(signal, fs=Fs, nperseg=window_length, noverlap=window_overlap, scaling="spectrum")
    Sxx_db = 10*np.log10(Sxx) # Or else only visible near 0Hz
    plt.figure()
    plt.pcolormesh(f, t, Sxx_db.T, shading="gouraud")
    plt.xlabel("Frequency")
    plt.ylabel("Time")
    plt.xlim(0,5)
    plt.show()


# ------------------ File Path and Macros ------------------

filename = 'tfo_dataset.csv'
Fs = 8000  # Sampling frequency in Hz
SSD = [1.5, 3, 4.5, 7, 10]  # Source-to-Detector Distances

# ------------------ Load Data ------------------

T = pd.read_csv(filename)
detector_data = T[['ch4Volts']].to_numpy().T

# ------------------ Estimate Carrier Frequencies ------------------

f1, f2 = estimate_carrier_frequencies(detector_data, Fs)
print(f"Estimated carrier frequencies: f1 = {f1:.2f} Hz, f2 = {f2:.2f} Hz")

# ------------------ Demodulate with I/Q Method ------------------

WL1_D4_demod = iq_demodulate(detector_data, f1, Fs)
WL2_D4_demod = iq_demodulate(detector_data, f2, Fs)

# ------------------ Down-Sample by 100x ------------------

WL1_D4_down = WL1_D4_demod[::100]
WL2_D4_down = WL2_D4_demod[::100]

# ------------------ Plot Spectrogram ------------------

plot_spectrogram(WL2_D4_down, Fs / 100, 60, 0.5)

# ------------------ Local Functions ------------------
