import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft, butter, filtfilt
import argparse

def get_filter_coeffs(fs, cutoff=20, order=4):
    """Design the filter once to avoid redundant calculations."""
    return butter(order, cutoff, fs=fs, btype='high')

def run_dsp_detector(signal, b, a, fs=100):
    """
    Applies the filter and runs STFT.
    """
    # 1. Apply Zero-Phase Filter
    filtered_signal = filtfilt(b, a, signal)

    # 2. Run STFT (Hann window, 32 samples)
    f, t_bins, Zxx = stft(filtered_signal, fs=fs, window='hann', nperseg=32, noverlap=24)
    spectrogram = np.abs(Zxx)

    # 3. Integrate Energy > 20Hz
    high_freq_indices = np.where(f > 20)[0]
    slip_energy = np.sum(spectrogram[high_freq_indices, :], axis=0)

    return t_bins, f, spectrogram, slip_energy, filtered_signal

def prepare_simulation_data(real_data_array=None):
    """Generates the test signal with synthetic 'Squeeze' and 'Slip' events."""
    # Base Signal
    if real_data_array is not None:
        base_signal = np.sum(real_data_array, axis=(1, 2))
    else:
        base_signal = np.zeros(1168)
        
    np.random.seed(42)
    base_signal += np.random.normal(0, 0.001, len(base_signal))
    augmented_signal = base_signal.copy()

    # Event A: Grip Squeeze (Low Freq Sigmoid)
    squeeze_start = 200
    t_seq = np.arange(len(base_signal))
    grip_increase = 5 / (1 + np.exp(-0.1 * (t_seq - squeeze_start)))
    augmented_signal += grip_increase

    # Event B: Slip (High Freq Noise)
    slip_start = 600
    slip_duration = 100
    white_noise = np.random.normal(0, 4.0, slip_duration)
    
    # Create texture filter (Using 0.4 Nyquist = 20Hz)
    b_tex, a_tex = butter(4, 0.4, btype='high') 
    friction_vibration = filtfilt(b_tex, a_tex, white_noise)
    augmented_signal[slip_start : slip_start + slip_duration] += friction_vibration

    return base_signal, augmented_signal, squeeze_start, slip_start, slip_duration, grip_increase, friction_vibration

def run_visualization(data_pack, dsp_pack, events, fs, filename='slip_detection.png'):
    """Master function to control all plots in ONE figure."""
    raw, grip, fric, combined = data_pack
    t_bins, freqs, spec, energy, filt_sig = dsp_pack
    t_sq, t_sl, d_sl = events
    
    # Calculate Threshold
    threshold = max(np.mean(energy) + 3*np.std(energy), 1.0)
    
    # Create One Unified Figure (4 Rows)
    fig, axs = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
    fig.suptitle("Tactile Slip Detection", fontsize=14, fontweight='bold')
    
    # Plot 1: Components (Decomposition)
    t = np.arange(len(raw))
    axs[0].plot(t, grip, color='orange', label='Grip (Intent)', linewidth=2)
    friction_full = np.zeros_like(raw)
    friction_full[t_sl:t_sl+d_sl] = fric
    axs[0].plot(t, friction_full, color='red', label='Friction (Event)', linewidth=1)
    axs[0].set_title("1. Signal Components (Ground Truth)")
    axs[0].set_ylabel("Force / Amp")
    axs[0].legend(loc='upper right')
    axs[0].grid(True, alpha=0.3)

    # Plot 2: Raw Input + Regions
    axs[1].plot(t, combined, color='blue', label='Sensor Raw Signal')
    axs[1].axvspan(t_sq, t_sq+100, color='yellow', alpha=0.3, label='Squeeze Region')
    axs[1].axvspan(t_sl, t_sl+d_sl, color='red', alpha=0.3, label='Slip Region')
    axs[1].set_title("2. Raw Sensor Input (What the Robot Sees)")
    axs[1].set_ylabel("Total Force")
    axs[1].legend(loc='upper right')
    axs[1].grid(True, alpha=0.3)

    # Plot 3: Spectrogram
    im = axs[2].pcolormesh(t_bins*fs, freqs, spec, shading='gouraud', cmap='inferno')
    axs[2].set_title("3. STFT Spectrogram (High-Pass Filtered > 20Hz)")
    axs[2].set_ylabel("Frequency (Hz)")
    plt.colorbar(im, ax=axs[2], label="Magnitude")

    # Plot 4: Decision Logic
    axs[3].plot(t_bins*fs, energy, color='green', linewidth=2, label='High-Freq Energy')
    axs[3].axhline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold ({threshold:.2f})')
    
    # Highlight detection logic
    trigger_points = np.where(energy > threshold)[0]
    if len(trigger_points) > 0:
        axs[3].scatter(t_bins[trigger_points]*fs, energy[trigger_points], color='red', zorder=5, s=20, label='Slip Detected')

    axs[3].set_title("4. Final Detector Output")
    axs[3].set_xlabel("Time (Samples)")
    axs[3].set_ylabel("Integrated Energy")
    axs[3].legend(loc='upper left')
    axs[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    print(f"Saving figure to '{filename}'...")
    plt.savefig(filename, dpi=150)
    plt.close()
    return threshold

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo-path', type=str, default=None)
    parser.add_argument('--sampling-rate', type=int, default=100)
    args = parser.parse_args()
    
    # A. Setup
    fs = args.sampling_rate
    print(f"Slip Detection | fs={fs}Hz")
    
    # B. Load Data & Prepare Sim
    real_data = np.load(args.demo_path) if args.demo_path else None
    base, full_sig, t_sq, t_sl, d_sl, grip_c, fric_c = prepare_simulation_data(real_data)
    
    # C. Design Filter
    b, a = get_filter_coeffs(fs, cutoff=20)
    
    # D. Run Detection
    t_bins, freqs, spec, energy, filt_sig = run_dsp_detector(full_sig, b, a, fs)
    
    # E. Visualize (Saves to file)
    print("Generating Plots...")
    events = (t_sq, t_sl, d_sl)
    data_pack = (base, grip_c, fric_c, full_sig)
    dsp_pack = (t_bins, freqs, spec, energy, filt_sig)
    
    threshold = run_visualization(data_pack, dsp_pack, events, fs)
    
    # F. Text Results
    detected = t_bins[np.where(energy > threshold)[0]] * fs
    print(f"\nResults (Threshold {threshold:.2f}):")
    if len(detected) > 0:
        print(f"  First Detection: t={detected[0]:.2f}")
        if abs(detected[0] - t_sl) < 50: print("  STATUS: SUCCESS")
        else: print("  STATUS: FAILURE (False Positive)")
    else:
        print("  STATUS: MISSED DETECTION")