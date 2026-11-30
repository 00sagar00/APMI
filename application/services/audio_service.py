import os
import sys
import pyttsx3
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
import matplotlib
import soundfile as sf
import tempfile
matplotlib.use('Agg')

# Add parent directory to path to import transcriber
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transcriber import SpeechToText

class AudioService:
    """Handles all audio-related operations: speech-to-text, text-to-speech, spectrogram generation"""
    
    def __init__(self):
        self.sample_rate = 16000
        self.tts_engine = None
        self.stt_model = None
        self.temp_files = []
        
        # Initialize Speech-to-Text model
        self._init_stt_model()
        
        # Initialize TTS with female voice
        self._init_tts_female_voice()
    
    def _init_stt_model(self):
        """Initialize the Wav2Vec2 model for speech-to-text"""
        try:
            self.stt_model = SpeechToText()
            print("✅ Speech-to-Text (Wav2Vec2) initialized")
        except Exception as e:
            print(f"⚠️ Could not load Wav2Vec2: {e}")
            print("   Will use fallback Google Speech Recognition")
            self.stt_model = None
    
    def _init_tts_female_voice(self):
        """Initialize Text-to-Speech with female voice"""
        try:
            # Try to use gTTS first (Google TTS - female voice by default)
            from gtts import gTTS
            self.use_gtts = True
            print("✅ Using gTTS for female voice TTS")
        except ImportError:
            print("⚠️ gTTS not installed. Falling back to pyttsx3 with female voice.")
            self.use_gtts = False
            
            # Initialize pyttsx3 and find female voice
            self.tts_engine = pyttsx3.init()
            voices = self.tts_engine.getProperty('voices')
            
            # List of female voice keywords
            female_keywords = ['female', 'zira', 'hazel', 'susan', 'linda', 'anna', 'mary', 'julie', 'kate', 'emma']
            
            # Find female voice
            female_voice = None
            for voice in voices:
                voice_lower = voice.name.lower()
                if any(keyword in voice_lower for keyword in female_keywords):
                    female_voice = voice.id
                    print(f"  🎤 Found female voice: {voice.name}")
                    break
            
            if female_voice:
                self.tts_engine.setProperty('voice', female_voice)
                print("✅ Female voice TTS initialized")
            else:
                print("⚠️ No female voice found, using default voice")
                print("   Available voices:")
                for voice in voices:
                    print(f"     - {voice.name}")
            
            # Set voice properties
            self.tts_engine.setProperty('rate', 160)    # Slightly slower for better clarity
            self.tts_engine.setProperty('volume', 0.95)  # Good volume level
    
    def cleanup_temp_files(self):
        """Clean up temporary files"""
        for temp_file in self.temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except:
                pass
        self.temp_files = []
    
    def convert_audio_to_wav(self, audio_path):
        """
        Convert any audio format to WAV format compatible with librosa
        """
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            return audio_path
        except Exception as e:
            print(f"  ⚠️ Direct load failed: {e}, converting format...")
            
            try:
                from pydub import AudioSegment
                
                temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                temp_wav.close()
                self.temp_files.append(temp_wav.name)
                
                audio_segment = AudioSegment.from_file(audio_path)
                audio_segment = audio_segment.set_frame_rate(self.sample_rate).set_channels(1)
                audio_segment.export(temp_wav.name, format="wav")
                
                print(f"  ✅ Converted to WAV: {temp_wav.name}")
                return temp_wav.name
                
            except Exception as e2:
                print(f"  ❌ Conversion failed: {e2}")
                raise
    
    def speech_to_text(self, audio_path):
        """Convert speech to text using Wav2Vec2 or fallback"""
        if self.stt_model:
            try:
                wav_path = self.convert_audio_to_wav(audio_path)
                return self.stt_model.transcribe(wav_path)
            except Exception as e:
                print(f"  ⚠️ Wav2Vec2 failed: {e}, using fallback...")
        
        try:
            import speech_recognition as sr
            print("  🎤 Using Google Speech Recognition (fallback)...")
            recognizer = sr.Recognizer()
            wav_path = self.convert_audio_to_wav(audio_path)
            
            with sr.AudioFile(wav_path) as source:
                audio = recognizer.record(source)
            text = recognizer.recognize_google(audio)
            return text.lower()
        except Exception as e:
            print(f"  ❌ Fallback also failed: {e}")
            return ""
    
    def text_to_speech(self, text, output_path):
        """Convert text to speech with FEMALE VOICE"""
        try:
            if self.use_gtts:
                # Use gTTS (Google Text-to-Speech) - female voice by default
                from gtts import gTTS
                tts = gTTS(text=text, lang='en', slow=False)
                tts.save(output_path)
                return output_path
            else:
                # Use pyttsx3 with female voice
                if self.tts_engine is None:
                    self._init_tts_female_voice()
                
                self.tts_engine.save_to_file(text, output_path)
                self.tts_engine.runAndWait()
                return output_path
                
        except Exception as e:
            print(f"TTS error: {e}")
            return None
    
    def audio_to_mel_spectrogram(self, audio_path, target_size=(224, 224)):
        """
        Convert audio file to mel-spectrogram image for MobileNetV2
        Using exact method from your dataset extraction
        """
        try:
            print(f"  📊 Generating mel-spectrogram from: {audio_path}")
            
            wav_path = self.convert_audio_to_wav(audio_path)
            
            # Load audio
            try:
                y, sr = librosa.load(wav_path, sr=self.sample_rate, duration=10)
            except Exception as e:
                print(f"  ⚠️ Librosa load failed: {e}, trying with soundfile...")
                y, sr = sf.read(wav_path)
                if sr != self.sample_rate:
                    y = librosa.resample(y, orig_sr=sr, target_sr=self.sample_rate)
                    sr = self.sample_rate
            
            # Pad or trim to exactly 10 seconds
            target_length = self.sample_rate * 10
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)))
            else:
                y = y[:target_length]
            
            # Create Mel Spectrogram (EXACT same as your dataset extraction)
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
            S_dB = librosa.power_to_db(S, ref=np.max)
            
            print(f"  Mel spectrogram shape: {S_dB.shape}")
            
            # Create figure for MobileNetV2 input
            fig, ax = plt.subplots(figsize=(2.24, 2.24), dpi=100)
            
            # Display Mel Spectrogram
            librosa.display.specshow(
                S_dB, 
                sr=sr, 
                x_axis='time', 
                y_axis='mel', 
                fmax=8000,
                ax=ax,
                cmap='viridis'
            )
            
            ax.set_axis_off()
            
            # Save to buffer
            buf = BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, facecolor='black')
            plt.close(fig)
            buf.seek(0)
            
            # Convert to PIL Image
            img_pil = Image.open(buf).convert('RGB')
            
            # Resize to target size
            if img_pil.size != target_size:
                img_pil = img_pil.resize(target_size, Image.Resampling.LANCZOS)
            
            # Convert to numpy array and normalize
            img_array = np.array(img_pil).astype(np.float32) / 255.0
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            print(f"  ✅ Spectrogram generated: {img_array.shape}")
            
            # Save debug image
            os.makedirs('static/spectrograms', exist_ok=True)
            debug_filename = f"static/spectrograms/debug_{os.path.basename(audio_path)}.png"
            img_pil.save(debug_filename)
            print(f"  📸 Debug image saved: {debug_filename}")
            
            return img_array
            
        except Exception as e:
            print(f"❌ Spectrogram error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_comparison_spectrograms(self, audio_path, output_path):
        """
        Generate both regular and mel spectrograms for comparison
        """
        try:
            wav_path = self.convert_audio_to_wav(audio_path)
            y, sr = librosa.load(wav_path, sr=self.sample_rate, duration=10)
            
            target_length = self.sample_rate * 10
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)))
            else:
                y = y[:target_length]
            
            # Regular Spectrogram (STFT)
            D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
            
            # Mel Spectrogram
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
            S_dB = librosa.power_to_db(S, ref=np.max)
            
            plt.figure(figsize=(14, 6))
            
            plt.subplot(1, 2, 1)
            librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
            plt.colorbar(format='%+2.0f dB')
            plt.title("Regular Spectrogram (STFT)")
            
            plt.subplot(1, 2, 2)
            librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', fmax=8000)
            plt.colorbar(format='%+2.0f dB')
            plt.title("Mel Spectrogram")
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  📸 Comparison spectrograms saved: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Failed to generate comparison spectrograms: {e}")
            return None
    
    def extract_audio_features(self, audio_path):
        """Extract comprehensive audio features for analysis"""
        try:
            wav_path = self.convert_audio_to_wav(audio_path)
            y, sr = librosa.load(wav_path, sr=self.sample_rate, duration=10)
            
            target_length = self.sample_rate * 10
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)))
            else:
                y = y[:target_length]
            
            features = {}
            
            # RMS Energy
            rms = librosa.feature.rms(y=y)[0]
            features['energy_mean'] = np.mean(rms)
            features['energy_std'] = np.std(rms)
            
            # Pitch
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_values = pitches[pitches > 0]
            if len(pitch_values) > 0:
                features['pitch_mean'] = np.mean(pitch_values)
                features['pitch_std'] = np.std(pitch_values)
            else:
                features['pitch_mean'] = 0
                features['pitch_std'] = 0
            
            # Zero Crossing Rate
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            features['zcr_mean'] = np.mean(zcr)
            
            # Spectral Centroid
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features['spectral_centroid_mean'] = np.mean(spectral_centroids)
            
            # MFCCs
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            for i in range(13):
                features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
                features[f'mfcc_{i+1}_std'] = np.std(mfccs[i])
            
            # Mel Spectrogram features
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
            S_dB = librosa.power_to_db(S, ref=np.max)
            features['mel_spectrogram_mean'] = np.mean(S_dB)
            features['mel_spectrogram_std'] = np.std(S_dB)
            
            # Duration and speech rate
            duration = len(y) / sr
            features['duration'] = duration
            features['speech_rate'] = len(y) / (duration * 10000) if duration > 0 else 0
            
            # Silence percentage
            silence_threshold = 0.01
            silence_frames = np.sum(rms < silence_threshold)
            features['silence_percentage'] = (silence_frames / len(rms)) * 100
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return {}
    
    def get_audio_duration(self, audio_path):
        """Get duration of audio file in seconds"""
        try:
            wav_path = self.convert_audio_to_wav(audio_path)
            y, sr = librosa.load(wav_path, sr=self.sample_rate)
            return len(y) / sr
        except Exception as e:
            print(f"Duration detection error: {e}")
            return 0
    
    def is_valid_audio(self, audio_path, min_duration=1.0, max_silence=80):
        """Check if audio is valid (not too short, not too silent)"""
        duration = self.get_audio_duration(audio_path)
        
        if duration < min_duration:
            return False, f"Audio too short ({duration:.1f}s < {min_duration}s)"
        
        features = self.extract_audio_features(audio_path)
        silence_percentage = features.get('silence_percentage', 0)
        
        if silence_percentage > max_silence:
            return False, f"Too much silence ({silence_percentage:.1f}% > {max_silence}%)"
        
        return True, "Valid audio"
    
    def save_spectrogram_debug(self, audio_path, output_path):
        """Save mel spectrogram as image for debugging"""
        try:
            wav_path = self.convert_audio_to_wav(audio_path)
            y, sr = librosa.load(wav_path, sr=self.sample_rate, duration=10)
            
            target_length = self.sample_rate * 10
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)))
            else:
                y = y[:target_length]
            
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
            S_dB = librosa.power_to_db(S, ref=np.max)
            
            plt.figure(figsize=(12, 4))
            librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', fmax=8000)
            plt.colorbar(format='%+2.0f dB')
            plt.title(f'Mel Spectrogram - {os.path.basename(audio_path)}')
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  📸 Mel spectrogram saved: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Failed to save spectrogram: {e}")
            return None