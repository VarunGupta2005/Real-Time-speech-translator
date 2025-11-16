import wave
from piper.voice import PiperVoice

# Path to the downloaded voice model
model_path = "C:\\Users\\varun\\coding\\realtime_speech_translator\\piper-voices\\hi\\hi_IN\\pratham\\medium\\hi_IN-pratham-medium.onnx"

# Create a PiperVoice object
voice = PiperVoice.load(model_path)

# Text to be synthesized
text =  "मुझे बचाने में सक्षम होने के लिए, अब तक, हाँ। मुझे नहीं पता कि इसे क्या रोकना चाहिए, नियंत्रित करना चाहिए।"

# Synthesize the audio to a WAV file
with wave.open("output.wav", "wb") as wav_file:
    voice.synthesize_wav(text, wav_file)

print("Speech synthesized and saved to output.wav")