#!/usr/bin/env python3
# scripts/generate_alarm.py
# Run this to create a placeholder alarm.wav in assets/
# If you have a real alarm.wav, place it in assets/ instead.

import wave
import struct
import math
import os

OUTPUT = os.path.join(os.path.dirname(__file__), '..', 'assets', 'alarm.wav')

def generate_beep(filename, frequency=880, duration=1.5, volume=0.6, sample_rate=44100):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    n_samples = int(sample_rate * duration)
    with wave.open(filename, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        for i in range(n_samples):
            t = i / sample_rate
            # Beep with slight fade-out
            fade = max(0.0, 1.0 - t / duration)
            val = volume * fade * math.sin(2 * math.pi * frequency * t)
            f.writeframes(struct.pack('<h', int(val * 32767)))
    print(f"Generated: {filename}")

if __name__ == "__main__":
    generate_beep(OUTPUT)
