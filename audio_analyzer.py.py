import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt


# 1. Signal Analysis
def analyze_signal(signal, sample_rate):

    signal = np.array(signal, dtype=np.float64)
    peak = np.max(np.abs(signal))
    energy = np.sum(np.abs(signal) ** 2)
    avpower = energy / signal.size
    dc = np.mean(signal)
    powerdc = dc ** 2
    powerac = avpower - powerdc
    rms = np.sqrt(avpower)
    duration = signal.shape[0] / sample_rate

    if peak > 0:
        peak_dbfs = np.log10(peak) * 20
    else:
        peak_dbfs = -np.inf

    if rms > 0:
        rms_dbfs = np.log10(rms) * 20
    else:
        rms_dbfs = -np.inf

    return {
        "energy": energy,
        "avpower": avpower,
        "dc": dc,
        "powerdc": powerdc,
        "powerac": powerac,
        "rms": rms,
        "peak": peak,
        "duration": duration,
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs
    }

def print_results(results):


    print(f"Energy: {results['energy']:.3f}")
    print(f"Average Power: {results['avpower']:.6f}")
    print(f"DC Offset: {results['dc']:.6f}")
    print(f"DC Power: {results['powerdc']:.6f}")
    print(f"AC Power: {results['powerac']:.6f}")
    print(f"RMS: {results['rms']:.5f}")
    print(f"Peak: {results['peak']:.5f}")
    print(f"Duration: {results['duration']:.2f} sec")
    print(f"Peak Level: {results['peak_dbfs']:.2f} dBFS")
    print(f"RMS Level: {results['rms_dbfs']:.2f} dBFS")




#dcoffset

def remove_dc_offset(signal):
    dc_offset = np.mean(signal)
    corrected_signal = signal - dc_offset
    return corrected_signal


#visualisation

def plot_signal(signal, sample_rate):
    time = np.arange(len(signal)) / sample_rate
    plt.plot(time, signal)
    plt.title("Audio Waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.xlim(0, 0.01)
    plt.show()






# 2. WAV File Loading
sample_rate, signal = wavfile.read("audio.wav")


# 3. PCM Normalization
if signal.dtype == np.int16:
    signal = signal / 32768

elif signal.dtype == np.int32:
    signal = signal / 2147483648

elif signal.dtype == np.uint8:
    signal = (signal.astype(np.float64) - 128) / 128

elif signal.dtype in (np.float32, np.float64):
    pass

else:
    raise ValueError("Unsupported audio format")


# 4. Channel Detection and Analysis
if signal.ndim == 1:
    print("Mono:")
    result = (analyze_signal(signal, sample_rate))
    print_results(result)

    print("Mono — Corrected:")
    corrected_signal = remove_dc_offset(signal)
    corrected_results = analyze_signal(corrected_signal, sample_rate)
    print_results(corrected_results)

    plot_signal(signal, sample_rate)
    plot_signal(corrected_signal, sample_rate)

elif signal.ndim == 2 and signal.shape[1] == 2:
    print("Left:")
    result = (analyze_signal(signal[:, 0], sample_rate))
    print_results(result)
    plot_signal(signal[:, 0], sample_rate)


    print("Right:")
    result = (analyze_signal(signal[:, 1], sample_rate))
    print_results(result)
    plot_signal(signal[:, 1], sample_rate)


else:
    raise ValueError("Unsupported channel configuration")




plot_signal(signal, sample_rate)
