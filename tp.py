voice = PiperVoice.load(PIPER_HINDI_VOICE_MODEL)
print("Voice sample rate:", voice.sample_rate)
print("Voice phoneme id count:", len(voice.phoneme_id_map))
print("Voice initialized:", voice is not None)
