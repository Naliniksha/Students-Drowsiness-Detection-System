import wave
import numpy as np

sample_rate = 44100  # Hz
duration = 1  # seconds
frequency = 440.0  # Hz (A4 note)

t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
audio_data = (np.sin(2 * np.pi * frequency * t) * 32767).astype(np.int16)

with wave.open("alert.wav", "w") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(sample_rate)
    f.writeframes(audio_data.tobytes())
