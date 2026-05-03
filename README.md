# 🎤 Speech Recognition System — Task 2

A functional Python speech-to-text system that transcribes short audio clips using pre-trained models.  
Supports **Google Web Speech API**, **CMU Sphinx (offline)**, and **Wav2Vec2 (Hugging Face)**.

---

## 🚀 Features

| Feature | Details |
|---|---|
| **Google Web Speech API** | Fast, accurate — requires internet connection |
| **CMU Sphinx** | Fully offline — no internet needed |
| **Wav2Vec2 (facebook/wav2vec2-base-960h)** | Offline, high accuracy via Hugging Face |
| **Microphone input** | Record live audio and transcribe instantly |
| **WAV file input** | Transcribe any `.wav` audio file |
| **Interactive mode** | Keep transcribing multiple files in one session |
| **Audio metadata display** | Shows duration, sample rate, bit depth |

---

## 📁 Project Structure

```
speech_recognition_system/
├── speech_recognizer.py    # Main script
├── requirements.txt        # Dependencies
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/speech-recognition-system.git
cd speech-recognition-system
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> For **Wav2Vec2** (optional, high accuracy):
> ```bash
> pip install transformers torch torchaudio
> ```

---

## ▶️ Usage

### Run demo (Google engine, auto-generates test audio)

```bash
python speech_recognizer.py
```

### Transcribe your own WAV file

```bash
python speech_recognizer.py --file your_audio.wav
```

### Record from microphone (5 seconds)

```bash
python speech_recognizer.py --mic
```

### Choose a specific engine

```bash
# Google Web Speech API (default — needs internet)
python speech_recognizer.py --engine google --file audio.wav

# CMU Sphinx (fully offline)
python speech_recognizer.py --engine sphinx --file audio.wav

# Wav2Vec2 (offline, high accuracy)
python speech_recognizer.py --engine wav2vec --file audio.wav
```

### Set microphone recording duration

```bash
python speech_recognizer.py --mic --timeout 10
```

---

## 🧠 How It Works

### Engine 1 — Google Web Speech API
Uses the `SpeechRecognition` library to send audio to Google's cloud service and receive a text transcript. Fast and accurate for most accents but requires an internet connection.

### Engine 2 — CMU Sphinx
Uses the `pocketsphinx` backend inside `SpeechRecognition` for fully offline recognition. Works without internet but is less accurate than cloud models.

### Engine 3 — Wav2Vec2 (Hugging Face)
Loads `facebook/wav2vec2-base-960h`, a transformer model pre-trained on 960 hours of LibriSpeech audio. Runs entirely on your machine with high accuracy — ideal for sensitive data that shouldn't leave your device.

---

## 📊 Example Output

```
  🎵  Audio file : sample_audio.wav
  📊  Duration   : 4.2s  |  16000 Hz  |  1ch  |  16-bit
  🔧  Engine     : google

  📝  TRANSCRIPT:

     the quick brown fox jumps over the lazy dog
```

---

## 🔧 Supported Audio Format

| Property | Recommended value |
|---|---|
| Format | WAV (PCM) |
| Sample rate | 16000 Hz |
| Channels | Mono (1) |
| Bit depth | 16-bit |

> Use **Audacity** or `ffmpeg` to convert audio:
> ```bash
> ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
> ```

---

## 📦 Requirements

```
SpeechRecognition>=3.10.0
pyaudio>=0.2.13          # for microphone input
pocketsphinx>=5.0.0      # for offline Sphinx engine (optional)
transformers>=4.30.0     # for Wav2Vec2 (optional)
torch>=2.0.0             # for Wav2Vec2 (optional)
torchaudio>=2.0.0        # for Wav2Vec2 (optional)
```

---

## 📄 License

MIT License — free to use, modify, and distribute.
