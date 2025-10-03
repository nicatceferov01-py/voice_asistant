import sounddevice as sd
from scipy.io.wavfile import write
import whisper
import tempfile
import simpleaudio as sa
from TTS.api import TTS
import os

# 🔹 1. Whisper modeli (STT) nicat salam
print("🔄 Whisper modeli yüklənir...")
stt_model = whisper.load_model("small")
print("✅ Whisper hazırdır.")

# 🔹 2. Coqui TTS modeli (offline, Zephyr tipli yüksək keyfiyyətli səs)
# Model: multilinguallığa malik, TTS keyfiyyətli səslər üçün
tts_model = TTS(model_name="tts_models/multilingual/multi-dataset/your_tts", progress_bar=False)

# 🔹 3. Mikrofonla səs yazmaq
def record_audio(seconds=5, fs=16000):
    print("🎤 Danışın...")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()
    filename = tempfile.mktemp(prefix="input_", suffix=".wav")
    write(filename, fs, audio)
    return filename

# 🔹 4. STT – Whisper ilə Azərbaycan dilində
def speech_to_text(audio_file):
    result = stt_model.transcribe(audio_file, language="az")
    return result["text"]

# 🔹 5. Offline cavab generator
def generate_reply(user_text):
    user_text_lower = user_text.lower()
    if "salam" in user_text_lower:
        return "Salam! Necəsiz?"
    elif "necəsən" in user_text_lower:
        return "Mən yaxşıyam, təşəkkür edirəm!"
    elif "adın nədir" in user_text_lower:
        return "Mən sənin offline asistentinəm."
    elif "dayan" in user_text_lower or "çık" in user_text_lower:
        return "exit"
    else:
        return "Bağışla, bunu başa düşmədim."

# 🔹 6. TTS – mətni səsləndirmək
def text_to_speech(text):
    filename = tempfile.mktemp(prefix="reply_", suffix=".wav")
    tts_model.tts_to_file(text=text, file_path=filename)
    return filename

# 🔹 7. Audio oynatma
def play_audio(file):
    wave_obj = sa.WaveObject.from_wave_file(file)
    play_obj = wave_obj.play()
    play_obj.wait_done()

# 🔹 8. Əsas loop
def main():
    print("🤖 Azərbaycan dilində offline səsli asistan hazırdır. 'dayan' deyərək çıxın.")
    while True:
        audio_file = record_audio(5)
        user_text = speech_to_text(audio_file).strip()
        
        if not user_text:
            print("⚠ Səs tanınmadı, yenidən cəhd edin.")
            continue

        print(f"👤 Siz dediniz: {user_text}")
        reply_text = generate_reply(user_text)

        if reply_text == "exit":
            print("👋 Asistan dayandırıldı.")
            break

        print(f"🤖 Cavab: {reply_text}")
        reply_audio = text_to_speech(reply_text)
        play_audio(reply_audio)

if __name__ == "__main__":
    main()
