import librosa
import numpy as np

class SilenceDetector:
    """
    Detect silence and stalling in audio recordings
    """
    
    def __init__(self, silence_threshold=0.01, min_speech_duration=1.0):
        """
        Args:
            silence_threshold: RMS energy threshold for silence
            min_speech_duration: Minimum seconds of speech required
        """
        self.silence_threshold = silence_threshold
        self.min_speech_duration = min_speech_duration
    
    def detect_silence_percentage(self, audio, sr):
        """Calculate percentage of silence in audio"""
        rms = librosa.feature.rms(y=audio)[0]
        silence_frames = np.sum(rms < self.silence_threshold)
        total_frames = len(rms)
        return silence_frames / total_frames * 100
    
    def detect_speech_segments(self, audio, sr):
        """Detect segments containing speech"""
        rms = librosa.feature.rms(y=audio)[0]
        speech_segments = []
        in_speech = False
        start = 0
        
        for i, energy in enumerate(rms):
            frame_time = i * 512 / sr
            
            if energy > self.silence_threshold and not in_speech:
                in_speech = True
                start = frame_time
            elif energy <= self.silence_threshold and in_speech:
                in_speech = False
                end = frame_time
                if end - start >= self.min_speech_duration:
                    speech_segments.append((start, end))
        
        if in_speech:
            end = len(rms) * 512 / sr
            if end - start >= self.min_speech_duration:
                speech_segments.append((start, end))
        
        return speech_segments
    
    def is_stalling(self, audio, sr):
        """Check if user is stalling (long silence in middle)"""
        rms = librosa.feature.rms(y=audio)[0]
        window_size = int(sr * 2 / 512)
        
        long_silence_count = 0
        for i in range(len(rms) - window_size):
            window = rms[i:i+window_size]
            if np.mean(window) < self.silence_threshold:
                long_silence_count += 1
                if long_silence_count > 3:
                    return True
        return False
    
    def analyze_audio(self, audio_path):
        """Complete analysis of audio for silence and stalling"""
        try:
            audio, sr = librosa.load(audio_path, sr=16000, duration=10)
            
            silence_percentage = self.detect_silence_percentage(audio, sr)
            speech_segments = self.detect_speech_segments(audio, sr)
            is_stalling_detected = self.is_stalling(audio, sr)
            
            total_speech_duration = sum(end - start for start, end in speech_segments)
            
            return {
                'silence_percentage': silence_percentage,
                'speech_segments': speech_segments,
                'total_speech_duration': total_speech_duration,
                'is_stalling': is_stalling_detected,
                'has_meaningful_speech': total_speech_duration >= self.min_speech_duration
            }
        except Exception as e:
            print(f"Audio analysis error: {e}")
            return {
                'silence_percentage': 100,
                'speech_segments': [],
                'total_speech_duration': 0,
                'is_stalling': True,
                'has_meaningful_speech': False
            }