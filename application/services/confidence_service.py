import numpy as np
import librosa
import cv2
import os
import sys
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.confidence_model import ConfidenceModel


class ConfidenceService:
    """Handles confidence analysis using your trained MobileNetV2 model with mel-spectrogram chunks"""

    def __init__(self):
        model = "models/mobilenetv2_confidence.h5"
        self.model = ConfidenceModel()
        self.model_available = self.model.model is not None

        # Chunk processing parameters - matches your training data (3 seconds)
        self.chunk_duration = 3  # seconds
        self.sample_rate = 16000
        self.target_size = (224, 224)  # MobileNetV2 expects 224x224

        # Confidence thresholds (adjusted for better accuracy)
        self.confident_threshold = 0.65  # Higher threshold for confident
        self.non_confident_threshold = 0.50  # Lower threshold for non-confident

        if self.model_available:
            print(f"✅ Confidence Service ready with MobileNetV2")
            print(f"   Model input shape: {self.model.model.input_shape}")
            print(f"   Chunk duration: {self.chunk_duration}s")
        else:
            print(f"⚠️ Confidence Service - Model NOT loaded!")

    def split_audio_into_chunks(self, audio, sr):
        """
        Split audio into fixed-duration chunks (3 seconds)
        Returns list of audio chunks
        """
        chunk_samples = int(self.chunk_duration * sr)
        chunks = []

        for start in range(0, len(audio), chunk_samples):
            end = start + chunk_samples
            chunk = audio[start:end]

            # Pad if too short
            if len(chunk) < chunk_samples:
                pad_width = chunk_samples - len(chunk)
                chunk = np.pad(chunk, (0, pad_width))

            chunks.append(chunk)

        return chunks

    def chunk_to_spectrogram_image(self, chunk, sr):
        """
        Convert audio chunk to mel-spectrogram image
        Returns image ready for MobileNetV2 input (224, 224, 3)
        """
        # Step 1: Create mel-spectrogram
        S = librosa.feature.melspectrogram(
            y=chunk,
            sr=sr,
            n_mels=128,
            fmax=8000
        )

        # Step 2: Convert to dB scale
        S_db = librosa.power_to_db(S, ref=np.max)

        # Step 3: Normalize to 0-255
        S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min())
        S_img = np.uint8(S_norm * 255)

        # Step 4: Resize to 224x224
        S_resized = cv2.resize(S_img, self.target_size, interpolation=cv2.INTER_LINEAR)

        # Step 5: Convert to 3 channels (RGB) - MobileNetV2 expects 3 channels
        S_3ch = np.stack([S_resized, S_resized, S_resized], axis=-1)

        # Step 6: Normalize to [0, 1] for model input
        S_normalized = S_3ch.astype(np.float32) / 255.0

        return S_normalized

    def predict_chunk_confidence(self, spectrogram_image):
        """
        Predict confidence for a single chunk using MobileNetV2 model
        Returns probability scores for [non_confident, neutral, confident]
        """
        if not self.model_available or self.model.model is None:
            print(f"    ❌ Model not available")
            return None

        try:
            # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
            batch_input = np.expand_dims(spectrogram_image, axis=0)

            # Run prediction
            prediction = self.model.model.predict(batch_input, verbose=0)

            # prediction shape: (1, 3) where 3 = [non_confident, neutral, confident]
            return prediction[0]

        except Exception as e:
            print(f"    ❌ Prediction error: {e}")
            return None

    # def analyze_confidence_with_chunks(self, audio_path, audio_service):
    #     """
    #     Analyze confidence by splitting audio into chunks and running through model
    #     """
    #     try:
    #         print(f"  🔬 Analyzing confidence with chunk processing...")
    #
    #         # Step 1: Convert audio to WAV format
    #         wav_path = audio_service.convert_audio_to_wav(audio_path)
    #
    #         # Step 2: Load audio
    #         y, sr = librosa.load(wav_path, sr=self.sample_rate)
    #         total_duration = len(y) / sr
    #         print(f"  Audio duration: {total_duration:.2f}s")
    #
    #         # Step 3: Split into chunks
    #         chunks = self.split_audio_into_chunks(y, sr)
    #         num_chunks = len(chunks)
    #         print(f"  Split into {num_chunks} chunks ({self.chunk_duration}s each)")
    #
    #         if num_chunks == 0:
    #             print("  ⚠️ No chunks created, using fallback")
    #             return self._fallback_confidence(audio_path)
    #
    #         # Step 4: Process each chunk
    #         chunk_probs = []
    #         for i, chunk in enumerate(chunks):
    #             print(f"    Processing chunk {i + 1}/{num_chunks}...")
    #
    #             # Convert chunk to spectrogram image
    #             spec_img = self.chunk_to_spectrogram_image(chunk, sr)
    #
    #             # Debug: Print image stats
    #             if i == 0:
    #                 print(f"      Image shape: {spec_img.shape}, range: [{spec_img.min():.3f}, {spec_img.max():.3f}]")
    #
    #             # Predict confidence
    #             probs = self.predict_chunk_confidence(spec_img)
    #
    #             if probs is not None:
    #                 chunk_probs.append(probs)
    #                 label = np.argmax(probs)
    #                 label_name = ["non_confident", "neutral", "confident"][label]
    #                 print(
    #                     f"      Chunk {i + 1}: confident={probs[2]:.2%}, neutral={probs[1]:.2%}, non_confident={probs[0]:.2%} → {label_name}")
    #             else:
    #                 print(f"      ⚠️ Chunk {i + 1} prediction failed")
    #                 # Use neutral as fallback for failed chunk
    #                 chunk_probs.append(np.array([0.33, 0.34, 0.33]))
    #
    #         if not chunk_probs:
    #             print("  ⚠️ No chunks processed successfully, using fallback")
    #             return self._fallback_confidence(audio_path)
    #
    #         chunk_probs = np.array(chunk_probs)
    #
    #         # Step 5: Aggregate results
    #         # Extract class scores
    #         non_conf_scores = chunk_probs[:, 0]
    #         neutral_scores = chunk_probs[:, 1]
    #         conf_scores = chunk_probs[:, 2]
    #
    #         max_conf = np.max(conf_scores)
    #         max_non_conf = np.max(non_conf_scores)
    #         avg_conf = np.mean(conf_scores)
    #         avg_neutral = np.mean(neutral_scores)
    #         avg_non_conf = np.mean(non_conf_scores)
    #
    #         print(f"\n  📊 Aggregation:")
    #         print(f"    Max confident: {max_conf:.2%}, Max non-confident: {max_non_conf:.2%}")
    #         print(
    #             f"    Avg confident: {avg_conf:.2%}, Avg neutral: {avg_neutral:.2%}, Avg non-confident: {avg_non_conf:.2%}")
    #
    #         # Step 6: Final decision using weighted strategy
    #         # Strategy 1: If any chunk is highly confident, overall is confident
    #         if max_conf > self.confident_threshold:
    #             final_label = "confident"
    #             confidence_score = max_conf
    #             reason = f"High confidence chunk detected ({max_conf:.2%})"
    #         # Strategy 2: If any chunk is highly non-confident, overall is non-confident
    #         elif max_non_conf > self.non_confident_threshold:
    #             final_label = "non_confident"
    #             confidence_score = max_non_conf
    #             reason = f"Strong non-confident chunk detected ({max_non_conf:.2%})"
    #         # Strategy 3: Weighted average
    #         else:
    #             # Weight chunks by their confidence in the prediction
    #             weights = np.max(chunk_probs, axis=1)
    #             weighted_avg = np.average(chunk_probs, axis=0, weights=weights)
    #             final_idx = np.argmax(weighted_avg)
    #             final_label = ["non_confident", "neutral", "confident"][final_idx]
    #             confidence_score = weighted_avg[final_idx]
    #             reason = f"Weighted average (conf={weighted_avg[2]:.2%}, neutral={weighted_avg[1]:.2%}, non={weighted_avg[0]:.2%})"
    #
    #         print(f"\n  🎯 Final Result: {final_label} ({confidence_score:.2%})")
    #         print(f"  📝 Reason: {reason}")
    #
    #         return final_label, confidence_score
    #
    #     except Exception as e:
    #         print(f"❌ Chunk analysis error: {e}")
    #         import traceback
    #         traceback.print_exc()
    #         return self._fallback_confidence(audio_path)

    def analyze_confidence_with_chunks(self, audio_path, audio_service):
        """
        Analyze confidence by splitting audio into chunks and running through model
        """
        try:
            print(f"  🔬 Analyzing confidence with chunk processing...")

            # Step 1: Convert audio to WAV format
            wav_path = audio_service.convert_audio_to_wav(audio_path)

            # Step 2: Load audio
            y, sr = librosa.load(wav_path, sr=self.sample_rate)
            total_duration = len(y) / sr
            print(f"  Audio duration: {total_duration:.2f}s")

            # Step 3: Split into chunks
            chunks = self.split_audio_into_chunks(y, sr)
            num_chunks = len(chunks)
            print(f"  Split into {num_chunks} chunks ({self.chunk_duration}s each)")

            if num_chunks == 0:
                print("  ⚠️ No chunks created, using fallback")
                return self._fallback_confidence(audio_path)

            # Step 4: Process each chunk
            chunk_probs = []
            for i, chunk in enumerate(chunks):
                print(f"    Processing chunk {i + 1}/{num_chunks}...")

                # Convert chunk to spectrogram image
                spec_img = self.chunk_to_spectrogram_image(chunk, sr)

                # Debug: Print image stats
                if i == 0:
                    print(f"      Image shape: {spec_img.shape}, range: [{spec_img.min():.3f}, {spec_img.max():.3f}]")

                # Predict confidence
                probs = self.predict_chunk_confidence(spec_img)

                if probs is not None:
                    chunk_probs.append(probs)
                    label = np.argmax(probs)
                    label_name = ["non_confident", "neutral", "confident"][label]
                    print(
                        f"      Chunk {i + 1}: confident={probs[2]:.2%}, neutral={probs[1]:.2%}, non_confident={probs[0]:.2%} → {label_name}")
                else:
                    print(f"      ⚠️ Chunk {i + 1} prediction failed")
                    # Use neutral as fallback for failed chunk
                    chunk_probs.append(np.array([0.33, 0.34, 0.33]))

            if not chunk_probs:
                print("  ⚠️ No chunks processed successfully, using fallback")
                return self._fallback_confidence(audio_path)

            chunk_probs = np.array(chunk_probs)

            # Step 5: Aggregate results using the 'Sustained Tone' approach
            avg_probs = np.mean(chunk_probs, axis=0)
            avg_non_conf = avg_probs[0]
            avg_neutral = avg_probs[1]
            avg_conf = avg_probs[2]

            print(f"\n  📊 Interview Distribution:")
            print(f"    Avg Confident: {avg_conf:.2%}")
            print(f"    Avg Neutral: {avg_neutral:.2%}")
            print(f"    Avg Non-Confident: {avg_non_conf:.2%}")

            # Step 6: Final decision using Sustained Tone logic

            # Rule 1: The "Red Flag" Penalty
            if avg_non_conf > 0.25:
                final_label = "non_confident"
                confidence_score = float(avg_non_conf)
                reason = "Too much sustained hesitation/low energy."

            # # Rule 2: The "Commanding" Bonus
            # elif avg_conf > 0.30:
            #     final_label = "confident"
            #     confidence_score = float(avg_conf)
            #     reason = "Sustained confident delivery detected."

            # Rule 2: The "Commanding" Bonus
            elif avg_conf > 0.30:
                final_label = "confident"
                # We boost the score to accurately reflect a highly confident performance (e.g., 85% + the excess confidence)
                confidence_score = float(0.85 + (avg_conf - 0.30))
                # Cap it at 99% so it doesn't go over 1.0
                confidence_score = min(0.99, confidence_score)
                reason = "Sustained confident delivery detected."

            # Rule 3: The Professional Baseline
            else:
                final_label = "neutral"
                confidence_score = float(avg_neutral)
                reason = "Professional, steady technical delivery."

            print(f"\n  🎯 Final Result: {final_label} ({confidence_score:.2%})")
            print(f"  📝 Reason: {reason}")

            return final_label, confidence_score

        except Exception as e:
            print(f"❌ Chunk analysis error: {e}")
            import traceback
            traceback.print_exc()
            return self._fallback_confidence(audio_path)

    def analyze_confidence(self, audio_path, audio_service):
        """
        Main method to analyze confidence - uses chunk processing
        """
        return self.analyze_confidence_with_chunks(audio_path, audio_service)

    def _fallback_confidence(self, audio_path):
        """Fallback to simple energy-based confidence detection"""
        try:
            print(f"  📊 Using fallback confidence detection")
            audio, sr = librosa.load(audio_path, sr=16000, duration=10)
            rms = librosa.feature.rms(y=audio)[0]
            energy = np.mean(rms)

            if energy > 0.03:
                return "confident", 0.85
            elif energy > 0.015:
                return "neutral", 0.55
            else:
                return "non_confident", 0.25
        except:
            return "neutral", 0.5

    def get_model_info(self):
        """Get information about the loaded model"""
        return self.model.get_model_info()