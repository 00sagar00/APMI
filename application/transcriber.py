import torch
import librosa
import soundfile as sf
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import os


class SpeechToText:
    def __init__(self, model_name="facebook/wav2vec2-large-960h-lv60-self", device=None):
        """
        Initialize model and processor
        """
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            else:
                try:
                    import torch_directml
                    if torch_directml.is_available():
                        self.device = torch_directml.device()
                    else:
                        self.device = "cpu"
                except ImportError:
                    self.device = "cpu"
        else:
            self.device = device

        print(f"[INFO] Loading Speech-to-Text model on {self.device}...")

        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        #self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name, use_safetensors=True).to(self.device)
        self.model.eval()

        print(f"[INFO] Speech-to-Text model loaded successfully!")

    def load_audio(self, file_path):
        try:
            audio, sr = librosa.load(file_path, sr=16000)
            return audio
        except Exception as e:
            print(f"  ⚠️ Librosa failed: {e}, trying alternative method...")
            try:
                from pydub import AudioSegment
                audio_segment = AudioSegment.from_file(file_path)
                audio_segment = audio_segment.set_frame_rate(16000).set_channels(1)
                temp_path = file_path + "_temp.wav"
                audio_segment.export(temp_path, format="wav")
                audio, sr = librosa.load(temp_path, sr=16000)
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                return audio
            except Exception as e2:
                print(f"  ❌ Alternative method also failed: {e2}")
                raise

    def transcribe(self, file_path):
        try:
            audio = self.load_audio(file_path)

            input_values = self.processor(
                audio,
                return_tensors="pt",
                padding=True,
                sampling_rate=16000
            ).input_values.to(self.device)

            with torch.no_grad():
                logits = self.model(input_values).logits

            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = self.processor.batch_decode(predicted_ids)[0]

            return transcription.lower()

        except Exception as e:
            print(f"  ❌ Transcription error: {e}")
            return ""

    def transcribe_with_timestamps(self, file_path):
        return self.transcribe(file_path)