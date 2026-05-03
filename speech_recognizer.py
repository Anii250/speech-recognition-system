"""
Speech Recognition System
==========================
Task 2 — A functional speech-to-text system that transcribes short audio clips.

Supports THREE recognition engines:
  1. Google Web Speech API  (via SpeechRecognition library — free, needs internet)
  2. Sphinx                 (via SpeechRecognition library — fully offline, less accurate)
  3. Wav2Vec2               (via Hugging Face Transformers — offline, high accuracy)

Usage:
  python speech_recognizer.py                        # demo with a generated test wav
  python speech_recognizer.py --file audio.wav       # transcribe your own file
  python speech_recognizer.py --engine wav2vec       # choose engine
  python speech_recognizer.py --mic                  # record from microphone
"""

import os
import sys
import wave
import math
import struct
import argparse
import tempfile

# ─────────────────────────────────────────────
#  1. HELPERS — generate a simple test WAV
# ─────────────────────────────────────────────

def generate_test_wav(path: str, duration: float = 2.0, freq: float = 440.0):
    """
    Write a pure-tone WAV file so the demo works without any audio file.
    Real speech audio will produce a real transcript; a tone will produce noise.
    """
    sample_rate = 16000
    n_samples   = int(sample_rate * duration)
    amplitude   = 16000

    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # 16-bit
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            value = int(amplitude * math.sin(2 * math.pi * freq * i / sample_rate))
            wf.writeframes(struct.pack("<h", value))


def wav_info(path: str) -> dict:
    """Return basic metadata about a WAV file."""
    with wave.open(path, "r") as wf:
        return {
            "channels"   : wf.getnchannels(),
            "sample_rate": wf.getframerate(),
            "duration_s" : round(wf.getnframes() / wf.getframerate(), 2),
            "sample_width": wf.getsampwidth() * 8,
        }


# ─────────────────────────────────────────────
#  2. ENGINE A — SpeechRecognition (Google / Sphinx)
# ─────────────────────────────────────────────

class SpeechRecognitionEngine:
    """
    Wraps the `SpeechRecognition` library.
    Supports Google Web Speech API (online) and CMU Sphinx (offline).

    Install:  pip install SpeechRecognition
    Sphinx:   pip install pocketsphinx        (for offline mode)
    """

    def __init__(self, backend: str = "google"):
        self.backend = backend
        self._r = None

    def _get_recognizer(self):
        if self._r is None:
            try:
                import speech_recognition as sr  # type: ignore
                self._r = sr
            except ImportError:
                raise ImportError(
                    "SpeechRecognition not installed.\n"
                    "Run:  pip install SpeechRecognition"
                )
        return self._r

    def transcribe_file(self, audio_path: str) -> str:
        sr = self._get_recognizer()
        recognizer = sr.Recognizer()

        with sr.AudioFile(audio_path) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.3)
            audio = recognizer.record(source)

        if self.backend == "sphinx":
            try:
                return recognizer.recognize_sphinx(audio)
            except Exception as e:
                return f"[Sphinx error: {e}]"
        else:
            try:
                return recognizer.recognize_google(audio)
            except sr.UnknownValueError:
                return "[Could not understand audio]"
            except sr.RequestError as e:
                return f"[Google API error: {e}]"

    def transcribe_microphone(self, timeout: int = 5) -> str:
        sr = self._get_recognizer()
        recognizer = sr.Recognizer()

        print(f"  🎙️  Listening for up to {timeout} seconds … speak now!")
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=timeout)
            except sr.WaitTimeoutError:
                return "[Timeout — no speech detected]"

        if self.backend == "sphinx":
            try:
                return recognizer.recognize_sphinx(audio)
            except Exception as e:
                return f"[Sphinx error: {e}]"
        else:
            try:
                return recognizer.recognize_google(audio)
            except sr.UnknownValueError:
                return "[Could not understand audio]"
            except sr.RequestError as e:
                return f"[Google API error: {e}]"


# ─────────────────────────────────────────────
#  3. ENGINE B — Wav2Vec2 (Hugging Face)
# ─────────────────────────────────────────────

class Wav2VecEngine:
    """
    Uses facebook/wav2vec2-base-960h for fully offline, high-accuracy transcription.

    Install:  pip install transformers torch torchaudio
    """

    MODEL = "facebook/wav2vec2-base-960h"

    def __init__(self):
        self._processor = None
        self._model     = None

    def _load(self):
        if self._model is None:
            try:
                import torch                                              # type: ignore
                from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC  # type: ignore
                import torchaudio                                         # type: ignore
                self._torch       = torch
                self._torchaudio  = torchaudio
                print(f"⏳  Loading Wav2Vec2 model ({self.MODEL}) — first run may take a minute …")
                self._processor   = Wav2Vec2Processor.from_pretrained(self.MODEL)
                self._model       = Wav2Vec2ForCTC.from_pretrained(self.MODEL)
                self._model.eval()
                print("✅  Wav2Vec2 model loaded.")
            except ImportError as e:
                raise ImportError(
                    f"Missing dependency: {e}\n"
                    "Run:  pip install transformers torch torchaudio"
                )

    def _load_wav(self, path: str):
        """Load a WAV file and resample to 16 kHz mono."""
        waveform, sample_rate = self._torchaudio.load(path)
        if sample_rate != 16000:
            resampler = self._torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=16000
            )
            waveform = resampler(waveform)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        return waveform.squeeze().numpy()

    def transcribe_file(self, audio_path: str) -> str:
        self._load()
        audio_input = self._load_wav(audio_path)

        inputs = self._processor(
            audio_input,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        with self._torch.no_grad():
            logits = self._model(**inputs).logits

        predicted_ids = self._torch.argmax(logits, dim=-1)
        return self._processor.batch_decode(predicted_ids)[0].lower()

    def transcribe_microphone(self, timeout: int = 5) -> str:
        """Record from microphone using SpeechRecognition, then run Wav2Vec2."""
        try:
            import speech_recognition as sr  # type: ignore
        except ImportError:
            raise ImportError("Run:  pip install SpeechRecognition")

        recognizer = sr.Recognizer()
        print(f"  🎙️  Recording for {timeout} seconds … speak now!")
        with sr.Microphone(sample_rate=16000) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=timeout)
            except sr.WaitTimeoutError:
                return "[Timeout — no speech detected]"

        # Save to temp WAV and run Wav2Vec2
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio.get_wav_data())
            tmp_path = tmp.name
        try:
            return self.transcribe_file(tmp_path)
        finally:
            os.unlink(tmp_path)


# ─────────────────────────────────────────────
#  4. FACTORY
# ─────────────────────────────────────────────

ENGINES = {
    "google" : lambda: SpeechRecognitionEngine(backend="google"),
    "sphinx"  : lambda: SpeechRecognitionEngine(backend="sphinx"),
    "wav2vec" : lambda: Wav2VecEngine(),
}


def get_engine(name: str):
    if name not in ENGINES:
        raise ValueError(f"Unknown engine '{name}'. Choose from: {list(ENGINES)}")
    return ENGINES[name]()


# ─────────────────────────────────────────────
#  5. DISPLAY HELPERS
# ─────────────────────────────────────────────

def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║       🎤  SPEECH RECOGNITION SYSTEM  —  Task 2           ║
║   Google API  |  CMU Sphinx  |  Wav2Vec2 (Transformers)  ║
╚══════════════════════════════════════════════════════════╝
""")


def print_result(engine_name: str, audio_path: str, transcript: str):
    info = {}
    try:
        info = wav_info(audio_path)
    except Exception:
        pass

    print(f"\n{'─'*60}")
    print(f"  🎵  Audio file : {os.path.basename(audio_path)}")
    if info:
        print(f"  📊  Duration   : {info.get('duration_s', '?')}s  |  "
              f"{info.get('sample_rate', '?')} Hz  |  "
              f"{info.get('channels', '?')}ch  |  "
              f"{info.get('sample_width', '?')}-bit")
    print(f"  🔧  Engine     : {engine_name}")
    print(f"{'─'*60}")
    print(f"\n  📝  TRANSCRIPT:\n")

    # Wrap long transcripts
    words, line = transcript.split(), []
    for w in words:
        line.append(w)
        if len(" ".join(line)) > 65:
            print("     " + " ".join(line))
            line = []
    if line:
        print("     " + " ".join(line))
    print()


# ─────────────────────────────────────────────
#  6. DEMO — compare all engines side-by-side
# ─────────────────────────────────────────────

def run_demo(engine_name: str, audio_path: str | None):
    print_banner()

    # Use provided file or generate a test tone
    own_file = audio_path is not None
    if not own_file:
        tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_wav.close()
        audio_path = tmp_wav.name
        print("  ℹ️   No audio file provided — generating a 2-second test tone.")
        print("  💡  For real transcription, pass:  --file your_audio.wav\n")
        generate_test_wav(audio_path)

    engine = get_engine(engine_name)

    print(f"  🔄  Transcribing with engine: {engine_name} …")
    transcript = engine.transcribe_file(audio_path)
    print_result(engine_name, audio_path, transcript)

    if not own_file:
        os.unlink(audio_path)

    # Interactive mode
    print("═" * 60)
    print("  ✏️   INTERACTIVE MODE — enter a path to an audio file.")
    print("  (Type  EXIT  to quit)\n")
    while True:
        try:
            user_input = input("  Path to WAV file: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.upper() == "EXIT":
            break
        if not os.path.isfile(user_input):
            print(f"  ⚠️  File not found: {user_input}\n")
            continue
        transcript = engine.transcribe_file(user_input)
        print_result(engine_name, user_input, transcript)

    print("\n  👋  Goodbye!\n")


# ─────────────────────────────────────────────
#  7. ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Speech Recognition System — Task 2"
    )
    parser.add_argument(
        "--engine",
        choices=list(ENGINES),
        default="google",
        help="Recognition engine to use (default: google)",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to a WAV audio file to transcribe",
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Record from microphone and transcribe",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=5,
        help="Mic recording timeout in seconds (default: 5)",
    )

    args = parser.parse_args()

    print_banner()
    engine = get_engine(args.engine)

    if args.mic:
        print(f"  🔧  Engine: {args.engine}\n")
        transcript = engine.transcribe_microphone(timeout=args.timeout)
        print(f"\n  📝  TRANSCRIPT:\n\n     {transcript}\n")
    elif args.file:
        if not os.path.isfile(args.file):
            print(f"  ❌  File not found: {args.file}")
            sys.exit(1)
        print(f"  🔧  Engine: {args.engine}\n  🔄  Transcribing …\n")
        transcript = engine.transcribe_file(args.file)
        print_result(args.engine, args.file, transcript)
    else:
        run_demo(engine_name=args.engine, audio_path=None)
