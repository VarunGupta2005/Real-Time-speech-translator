import os
import threading
import queue
import time

import pyaudio
import whisper
import argostranslate.package
import argostranslate.translate
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write, read
from piper.voice import PiperVoice
import stanza
import wave

# --- Configuration ---
MODEL_NAME = "medium"  # Whisper model size

PIPER_HINDI_VOICE_MODEL = "realtime_speech_translator\\piper-voices\\hi\\hi_IN\\pratham\\medium\\hi_IN-pratham-medium.onnx" # CHANGE THIS
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024
RECORD_SECONDS = 5  # Duration of each recording chunk
# Output audio settings
OUTPUT_DEVICE_INDEX = 3  # Set to an integer output device index to force a device
OUTPUT_GAIN = 2 # Simple post-gain multiplier for TTS audio
OUTPUT_DIR = "tts_output"
# --- Global Queues ---
audio_queue = queue.Queue()
text_queue = queue.Queue()

def setup_translation():
    """Downloads and sets up the Argos Translate package for English to Hindi."""
    # Download and install Stanza models
    stanza.download('en')
    
    # Update package index
    argostranslate.package.update_package_index()
    
    available_packages = argostranslate.package.get_available_packages()
    package_to_install = next(
        filter(
            lambda x: x.from_code == "en" and x.to_code == "hi",
            available_packages
        )
    )

    installed_packages = argostranslate.package.get_installed_packages()
    if package_to_install not in installed_packages:
        print(f"Downloading and installing Argos Translate package: {package_to_install.from_code} -> {package_to_install.to_code}")
        package_to_install.install()
    else:
        print("Argos Translate package already installed.")

def record_audio():
    """Continuously records audio and puts it into the audio_queue."""
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16,
                    channels=CHANNELS,
                    rate=SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=CHUNK_SIZE)

    print("Recording...")
    while True:
        frames = []
        for _ in range(0, int(SAMPLE_RATE / CHUNK_SIZE * RECORD_SECONDS)):
            data = stream.read(CHUNK_SIZE)
            frames.append(data)
        
        audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
        
        # Check audio volume
        rms = np.sqrt(np.mean(audio_data.astype(np.float64)**2))
        print(f"Audio RMS: {rms}")

        # Only queue audio if it's not silent
        if rms > 100: # You may need to adjust this threshold
            audio_queue.put(audio_data)
            print("Audio chunk recorded and queued.")
        else:
            print("Silence detected, skipping.")

def transcribe_audio(model):
    """Transcribes audio from the audio_queue using Whisper."""
    while True:
        audio_data = audio_queue.get()
        if audio_data is None:
            break
        
        print("Audio chunk received for transcription.")
        # Convert to float32
        audio_float32 = audio_data.astype(np.float32) / 32768.0
        
        result = model.transcribe(audio_float32, fp16=False)
        english_text = result["text"]
        print(f"Whisper transcription: '{english_text}'")
        if english_text.strip():
            print(f"English: {english_text}")
            text_queue.put(english_text)

def translate_text(voice):
    """Translates text from the text_queue using Argos Translate."""
    from_code = "en"
    to_code = "hi"
    
    while True:
        english_text = text_queue.get()
        if english_text is None:
            break
        
        print("Translating text...")
        translated_text = argostranslate.translate.translate(english_text, from_code, to_code)
        print(f"Hindi: {translated_text}")
        speak_hindi(translated_text, voice)

def speak_hindi(text, voice):
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Build unique filename
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    safe_snippet = "".join(c for c in text[:20] if c.isalnum() or c in " _-").strip()
    if not safe_snippet:
        safe_snippet = "tts"
    filename = f"{timestamp}_{safe_snippet}.wav"
    output_path = os.path.join(OUTPUT_DIR, filename)

    # Synthesize to file
    with wave.open(output_path, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)

    print(f"Saved to: {output_path}")

    # Play back what we just saved
    try:
        from scipy.io.wavfile import read
        fs, data = read(output_path)

        # Optional simple gain using OUTPUT_GAIN if > 0
        if OUTPUT_GAIN and OUTPUT_GAIN != 1.0:
            import numpy as np
            d = data.astype(np.float32)
            d = np.clip(d * OUTPUT_GAIN, -32768.0, 32767.0)
            data = d.astype(np.int16)

        sd.play(data, fs)
        sd.wait()
        print("Finished playback.")
    except Exception as e:
        print(f"Playback failed: {e}")

def main():
    """Main function to start the real-time translator."""
    print("Setting up...")
    setup_translation()
    
    print("Loading Whisper model...")
    whisper_model = whisper.load_model(MODEL_NAME)

    print("Loading Piper model...")
    if not os.path.exists(PIPER_HINDI_VOICE_MODEL):
        print(f"Error: Piper model not found at {PIPER_HINDI_VOICE_MODEL}")
        return
    voice = PiperVoice.load(PIPER_HINDI_VOICE_MODEL)
    
    print("Starting threads...")
    record_thread = threading.Thread(target=record_audio, daemon=True)
    transcribe_thread = threading.Thread(target=transcribe_audio, args=(whisper_model,), daemon=True)
    translate_thread = threading.Thread(target=translate_text, args=(voice,), daemon=True)

    record_thread.start()
    transcribe_thread.start()
    translate_thread.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping translator...")
        audio_queue.put(None)
        text_queue.put(None)
        print("Threads signaled to stop.")

if __name__ == "__main__":
    main()
