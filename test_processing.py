"""
Quick test script to check if audio processing works.
Run this to diagnose where things might be hanging.
"""
import time
import numpy as np

print("=" * 50)
print("ACOUSTIX TUNER - Processing Test")
print("=" * 50)

# Test 1: Generate test audio (simulates 1 minute of audio)
print("\n[1/6] Generating 60s test audio...")
sr = 44100
duration = 60  # 1 minute
audio = np.random.rand(sr * duration).astype(np.float32) * 0.5
print(f"      Audio shape: {audio.shape}, dtype: {audio.dtype}")

# Test 2: Noise reduction (the slowest part)
print("\n[2/6] Testing noise reduction (this takes ~30-60 seconds)...")
start = time.time()
import noisereduce as nr
result = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.5, n_fft=2048, hop_length=1024)
print(f"      Done in {time.time() - start:.1f}s")

# Test 3: Echo reduction
print("\n[3/6] Testing echo reduction...")
start = time.time()
from scipy import signal
from scipy.ndimage import median_filter
n_fft = 2048
hop = 512
f, t, Zxx = signal.stft(audio, sr, nperseg=n_fft, noverlap=n_fft-hop)
mag = np.abs(Zxx)
dry = median_filter(mag, size=(1, 15))
print(f"      STFT shape: {Zxx.shape}")
print(f"      Done in {time.time() - start:.1f}s")

# Test 4: Compression (was bottleneck)
print("\n[4/6] Testing compression (vectorized)...")
start = time.time()
from scipy.ndimage import uniform_filter1d
window_size = int(sr * 0.02)
kernel = np.ones(window_size) / window_size
envelope = np.sqrt(np.convolve(audio ** 2, kernel, mode='same'))
envelope = uniform_filter1d(envelope, size=int(sr * 0.08))
gain = np.ones_like(audio)
threshold = 0.1
above = envelope > threshold
gain[above] = threshold / (envelope[above] + 1e-10)
result = audio * gain
print(f"      Done in {time.time() - start:.1f}s")

# Test 5: Filter operations
print("\n[5/6] Testing filter operations...")
start = time.time()
b, a = signal.butter(3, 0.01, btype='high')
result = signal.filtfilt(b, a, audio)
print(f"      Done in {time.time() - start:.1f}s")

# Test 6: File I/O
print("\n[6/6] Testing audio file I/O...")
start = time.time()
import soundfile as sf
import tempfile
import os
with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
    tmp_path = f.name
sf.write(tmp_path, audio, sr)
loaded, _ = sf.read(tmp_path)
os.unlink(tmp_path)
print(f"      Done in {time.time() - start:.1f}s")

print("\n" + "=" * 50)
print("ALL TESTS PASSED!")
print("=" * 50)
print("\nIf this completed, processing should work.")
print("The noise reduction step is the slowest - expect ~30-60s per minute of audio.")
print("For a 1hr video, noise reduction alone could take 30-60 minutes.")
