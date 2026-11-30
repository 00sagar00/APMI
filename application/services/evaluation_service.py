import sys
import os
import re

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils.silence_detect import SilenceDetector

class EvaluationService:
    """Handles answer comparison and evaluation"""
    
    def __init__(self):
        self.silence_detector = SilenceDetector()

    # def adjust_confidence_with_nlp(self, transcript, base_label, base_score):
    #     """
    #     Adjusts the audio-based confidence score based on transcribed text habits.
    #     """
    #     if not transcript or transcript == "[SKIPPED]":
    #         return base_label, base_score, "No transcript available.", 0
    #
    #     # Define the bad habits (using \b for exact word boundaries)
    #     filler_patterns = [
    #         r"\bum\b", r"\buh\b", r"\bah\b", r"\ber\b",
    #         r"\blike\b", r"\bbasically\b", r"\bliterally\b",
    #         r"\byou know\b", r"\bi mean\b", r"\bsort of\b", r"\bkind of\b", r"\bmaybe\b", r"\blike\b"
    #     ]
    #
    #     # Count them up (case insensitive)
    #     transcript_lower = transcript.lower()
    #     filler_count = 0
    #
    #     for pattern in filler_patterns:
    #         matches = re.findall(pattern, transcript_lower)
    #         filler_count += len(matches)
    #
    #     # Apply the Penalty Tiers
    #     penalty = 0.0
    #     nlp_feedback = ""
    #
    #     if filler_count <= 2:
    #         penalty = 0.0
    #         nlp_feedback = "Good verbal fluency."
    #     elif 3 <= filler_count <= 5:
    #         penalty = 0.10  # 10% drop
    #         nlp_feedback = f"Noticeable filler words used ({filler_count} times)."
    #     else:
    #         penalty = 0.15  # 25% drop
    #         nlp_feedback = f"Heavy use of filler words ({filler_count} times) impacted confidence."
    #
    #     # Calculate the new score (ensuring it never drops below 0.0)
    #     final_score = float(max(0.0, float(base_score) - penalty))
    #     final_label = base_label
    #
    #     # The Label Override Rule
    #     if final_score < 0.60 and base_label != "non_confident":
    #         final_label = "non_confident"
    #         nlp_feedback += " Score downgraded to non-confident."
    #
    #     print(f"\n  📝 NLP Analysis:")
    #     print(f"    Fillers detected: {filler_count}")
    #     print(f"    Original Audio Score: {float(base_score):.2%}")
    #     print(f"    New Adjusted Score: {final_score:.2%}")
    #
    #     return final_label, final_score, nlp_feedback, filler_count

    def adjust_confidence_with_nlp(self, transcript, base_label, base_score, audio_path=None):
        """
        Adjusts the audio-based confidence score based on transcribed text habits AND speaking pace.
        """
        if not transcript or transcript == "[SKIPPED]":
            # return base_label, base_score, "No transcript available.", 0
            return "non_confident", 0.05, "Question was skipped (confidence heavily penalized).", 0

        # --- 1. FILLER WORD ANALYSIS ---
        filler_patterns = [
            r"\bum\b", r"\buh\b", r"\bah\b", r"\ber\b",
            r"\blike\b", r"\bbasically\b", r"\bliterally\b",
            r"\byou know\b", r"\bi mean\b", r"\bsort of\b", r"\bkind of\b"
        ]

        import re
        transcript_lower = transcript.lower()
        filler_count = 0
        for pattern in filler_patterns:
            matches = re.findall(pattern, transcript_lower)
            filler_count += len(matches)

        filler_penalty = 0.0
        filler_feedback = ""

        if filler_count <= 2:
            filler_feedback = "Good verbal fluency."
        elif 3 <= filler_count <= 5:
            filler_penalty = 0.10
            filler_feedback = f"Noticeable filler words used ({filler_count} times)."
        else:
            filler_penalty = 0.25
            filler_feedback = f"Heavy use of filler words ({filler_count} times) impacted confidence."

        # --- 2. SPEAKING PACE (WPM) ANALYSIS ---
        wpm_penalty = 0.0
        wpm_feedback = ""
        wpm = 0

        if audio_path and os.path.exists(audio_path):
            try:
                import librosa
                # Get the length of the audio file in seconds
                duration = librosa.get_duration(path=audio_path)
                word_count = len(transcript.split())

                if duration > 5.0:  # Only judge pace if the answer is longer than 5 seconds
                    wpm = (word_count / duration) * 60

                    if wpm < 85:
                        wpm_penalty = 0.25  # Huge penalty for awkward silences
                        wpm_feedback = f"Speaking pace was very slow ({int(wpm)} WPM), indicating heavy hesitation."
                    elif wpm > 180:
                        wpm_penalty = 0.10  # Small penalty for rushing
                        wpm_feedback = f"Speaking pace was too fast ({int(wpm)} WPM), indicating rushing."
                    else:
                        wpm_feedback = f"Good speaking pace ({int(wpm)} WPM)."
            except Exception as e:
                print(f"Could not calculate WPM: {e}")

        # --- 3. APPLY FINAL PENALTIES ---
        total_penalty = filler_penalty + wpm_penalty
        final_score = float(max(0.0, float(base_score) - total_penalty))
        final_label = base_label

        combined_feedback = f"{filler_feedback} {wpm_feedback}".strip()

        # The Label Override Rule
        if final_score < 0.50 and base_label != "non_confident":
            final_label = "non_confident"
            combined_feedback += " Score downgraded to non-confident."

        print(f"\n  📝 NLP & Pace Analysis:")
        print(f"    Fillers detected: {filler_count}")
        if wpm > 0:
            print(f"    Speaking Pace: {int(wpm)} WPM")
        print(f"    Original Audio Score: {float(base_score):.2%}")
        print(f"    Total Penalty Applied: -{total_penalty:.2%}")
        print(f"    New Adjusted Score: {final_score:.2%}")

        return final_label, final_score, combined_feedback, filler_count
    
    def compare_answers(self, user_answer, expected_answer):
        """Compare user answer with expected answer"""
        if not user_answer or user_answer == "[SKIPPED]" or user_answer == "":
            return 0.0, "Skipped", "No answer provided"
        
        if not expected_answer:
            return 0.0, "Unable to evaluate", "No reference answer"
        
        try:
            # Clean expected answer
            expected_clean = expected_answer
            if "Candidate's Answer:" in expected_answer:
                expected_clean = expected_answer.split("Candidate's Answer:")[-1].strip()
            
            # TF-IDF similarity
            vectorizer = TfidfVectorizer(stop_words='english')
            tfidf_matrix = vectorizer.fit_transform([user_answer, expected_clean])
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            # Keyword overlap
            user_words = set(user_answer.lower().split())
            expected_words = set(expected_clean.lower().split())
            keyword_overlap = len(user_words & expected_words) / max(len(expected_words), 1)
            
            # Combined score
            final_score = (similarity + keyword_overlap) / 2
            
            # Determine correctness
            if final_score > 0.7:
                correctness = "Correct"
                feedback = "Excellent! Your answer matches well with the expected response."
            elif final_score > 0.4:
                correctness = "Partially Correct"
                feedback = "Good attempt. You covered some key points, but missed some important details."
            else:
                correctness = "Needs Improvement"
                feedback = "Your answer needs improvement. Review the expected answer for key points."
            
            return final_score, correctness, feedback
            
        except Exception as e:
            print(f"Answer comparison error: {e}")
            return 0.0, "Error", "Could not evaluate answer"
    
    def evaluate_answer_quality(self, audio_path, transcript):
        """
        Evaluate answer quality - less strict to avoid false auto-skips
        """
        try:
            audio_analysis = self.silence_detector.analyze_audio(audio_path)
        except Exception as e:
            print(f"Audio analysis error: {e}")
            audio_analysis = {'silence_percentage': 0, 'total_speech_duration': 0}
        
        # Don't auto-skip just because no speech detected - the STT might have failed
        # Only auto-skip if audio is extremely short or completely silent
        duration = audio_analysis.get('total_speech_duration', 0)
        silence = audio_analysis.get('silence_percentage', 0)
        
        # Check if audio is valid (not empty)
        if duration < 0.5:
            return {
                'is_valid': False,
                'reason': 'Audio too short (less than 0.5 seconds)',
                'audio_analysis': audio_analysis
            }
        
        # Only auto-skip if >95% silence (almost completely silent)
        if silence > 95:
            return {
                'is_valid': False,
                'reason': 'Almost no speech detected (over 95% silence)',
                'audio_analysis': audio_analysis
            }
        
        return {
            'is_valid': True,
            'reason': 'Valid answer',
            'audio_analysis': audio_analysis
        }
    
    def calculate_statistics(self, answers):
        """Calculate overall statistics from answers"""
        confidence_scores = [a['confidence_score'] for a in answers]
        similarity_scores = [a['similarity_score'] for a in answers]
        
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        avg_similarity = sum(similarity_scores) / len(similarity_scores) if similarity_scores else 0
        
        stats = {
            'avg_confidence': avg_confidence,
            'avg_confidence_percent': int(avg_confidence * 100),
            'avg_similarity': avg_similarity,
            'avg_similarity_percent': int(avg_similarity * 100),
            # 'confident_count': sum(1 for a in answers if a.get('confidence_label') == 'confident'),
            # 'non_confident_count': sum(1 for a in answers if a.get('confidence_label') == 'non_confident'),
            # 'neutral_count': sum(1 for a in answers if a.get('confidence_label') == 'neutral'),

            # Count based strictly on numeric score thresholds
            'confident_count': sum(1 for a in answers if a.get('confidence_score', 0.5) >= 0.70),
            'neutral_count': sum(1 for a in answers if 0.40 <= a.get('confidence_score', 0.5) < 0.70),
            'non_confident_count': sum(1 for a in answers if a.get('confidence_score', 0.5) < 0.40),
            'correct_count': sum(1 for a in answers if a.get('correctness') == 'Correct'),
            'partial_count': sum(1 for a in answers if a.get('correctness') == 'Partially Correct'),
            'needs_improvement_count': sum(1 for a in answers if a.get('correctness') == 'Needs Improvement'),
            'skipped_count': sum(1 for a in answers if a.get('correctness') in ['Skipped', 'Auto-Skipped', 'No answer provided'])
        }
        
        return stats