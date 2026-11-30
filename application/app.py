import os
import warnings
import logging
import time
from datetime import datetime
import sys

# # --- LOGGING SETUP ---
# # Create 'logs' folder if it doesn't exist
# log_dir = "logs"
# os.makedirs(log_dir, exist_ok=True)
#
# # Create a unique filename based on current date and time
# log_filename = datetime.now().strftime("session_%Y-%m-%d_%H-%M-%S.txt")
# log_path = os.path.join(log_dir, log_filename)
#
# # Open the file and redirect both Standard Output (print) and Errors (tracebacks)
# log_file = open(log_path, "w", encoding="utf-8")
# sys.stdout = log_file
# sys.stderr = log_file


# 1. Setup the File Logger
os.makedirs('logs', exist_ok=True)
timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
log_filename = f"logs/interview_system_{timestamp}.txt"

logging.basicConfig(
    filename=log_filename,
    filemode='a',
    format='%(asctime)s - %(message)s',
    level=logging.INFO
)

# 2. The Print Redirector Class
class PrintToLogger:
    def __init__(self, logger, level):
        self.logger = logger
        self.level = level

    def write(self, message):
        # Only log if it's not an empty newline
        if message.strip() != "":
            self.logger.log(self.level, message.strip())

    def flush(self):
        pass

# 3. INTERCEPT: Route ALL print() statements to the .txt file!
sys.stdout = PrintToLogger(logging.getLogger(), logging.INFO)
sys.stderr = PrintToLogger(logging.getLogger(), logging.ERROR)

# --- YOUR SUPPRESSION LOGIC ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message=".*resume_download.*")

print(f"--- Session Started at {datetime.now()} ---")

# CRITICAL FIX: Fixes the MobileNetV2 Crash by forcing legacy Keras
# os.environ['TF_USE_LEGACY_KERAS'] = '1'

from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import uuid
import time
import numpy as np
import json
import torch
from pathlib import Path


# Try to load AMD GPU support
def get_compute_device():
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_directml
        if torch_directml.is_available():
            print("🚀 AMD GPU Detected via DirectML!")
            return torch_directml.device()
    except ImportError:
        pass
    print("⚠️ No GPU detected. Falling back to CPU.")
    return "cpu"


GLOBAL_DEVICE = get_compute_device()

# Import services
from services.audio_service import AudioService
from services.confidence_service import ConfidenceService
from services.RetrievalEngine import RetrievalEngine
from services.InterviewEngine import InterviewEngine
from services.evaluation_service import EvaluationService

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-in-production'
CORS(app)

# Create directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('static/audio', exist_ok=True)
os.makedirs('static/reports', exist_ok=True)
os.makedirs('static/spectrograms', exist_ok=True)
os.makedirs('reports', exist_ok=True)

print("=" * 60)
print("🎤 AI Mock Interview System - Complete Integration")
print(f"⚡ Compute Device: {GLOBAL_DEVICE}")
print("=" * 60)

# Initialize services
print("\n📦 Initializing Audio Service...")
audio_service = AudioService()

print("\n📦 Initializing Evaluation Service...")
evaluation_service = EvaluationService()

print("\n📦 Initializing Confidence Service...")
confidence_service = ConfidenceService()

print("\n📖 Initializing Retrieval Engine...")
retrieval_engine = RetrievalEngine(
    indices_dir='models/indices',
    dataset_file='training_data/dataset_processed.json',
    embedding_model=None
)

print("\n🎯 Initializing Interview Engine with Fine-tuned T5...")
interview_engine = InterviewEngine(
    dataset_path='training_data/dataset_processed.json',
    indices_dir='models/indices',
    t5_model_path='models/best_model',
    embedding_model_name='all-MiniLM-L6-v2',
    max_questions=20,
    use_t5=True,
    device=GLOBAL_DEVICE,
    reports_dir='reports',
    verbose_retrieval=False,
    verbose_t5=False
)

print("\n✅ All systems initialized successfully!\n")

# Store active interview sessions
active_sessions = {}


# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'timestamp': time.time()})


@app.route('/api/topics', methods=['GET'])
def get_topics():
    topics = interview_engine.VALID_TOPICS
    return jsonify({'topics': topics})


@app.route('/api/start', methods=['POST'])
def start_interview():
    data = request.json
    topic = data.get('topic', 'General')
    total_questions = data.get('total_questions', 10)
    starting_difficulty = data.get('difficulty', 'Basic')

    session_id = str(uuid.uuid4())
    interview_engine.max_questions = total_questions
    first_question = interview_engine.start_interview(topic, starting_difficulty)

    active_sessions[session_id] = {
        'engine': interview_engine,
        'topic': topic,
        'total_questions': total_questions,
        'current_question_number': 1,
        'answers': [],
        'confidence_results': [],
        'start_time': time.time()
    }

    unique_time = int(time.time() * 1000)
    audio_filename = f"{session_id}_q1_{unique_time}.wav"
    audio_path = os.path.join('static/audio', audio_filename)
    audio_service.text_to_speech(first_question, audio_path)

    return jsonify({
        'session_id': session_id,
        'question': first_question,
        'question_number': 1,
        'total_questions': total_questions,
        'topic': topic,
        'audio_url': f"/static/audio/{audio_filename}"
    })


@app.route('/api/submit', methods=['POST'])
def submit_answer():
    overall_start = time.time()
    session_id = request.form.get('session_id')
    audio_file = request.files.get('audio_file')

    if session_id not in active_sessions:
        return jsonify({'error': 'Invalid session'}), 400

    session_data = active_sessions[session_id]
    interview_engine = session_data['engine']
    current_q_num = session_data['current_question_number']

    print(f"\n{'=' * 60}")
    print(f"📝 Processing Question {current_q_num}")
    print(f"{'=' * 60}")

    audio_filename = f"{session_id}_answer_{current_q_num}.wav"
    audio_path = os.path.join('uploads', audio_filename)

    if audio_file is None:
        return jsonify({'error': 'No audio file'}), 400

    audio_file.save(audio_path)

    print(f"\n[1/5] Speech to Text...")
    stt_start = time.time()

    # CRITICAL FIX: Grab the highly accurate transcript from the browser first
    frontend_transcript = request.form.get('transcript', '')

    if frontend_transcript and frontend_transcript.strip():
        transcript = frontend_transcript.strip()
        print(f"  🎤 Using browser Web Speech API: {transcript[:100]}...")
    else:
        print("  ⚠️ No frontend transcript, falling back to Wav2Vec2...")
        transcript = audio_service.speech_to_text(audio_path)

    stt_time = time.time() - stt_start

    if not transcript or transcript.strip() == "":
        transcript = "[Speech not detected]"

    print(f"\n[2/5] Confidence Analysis...")
    confidence_start = time.time()
    confidence_label, confidence_score = confidence_service.analyze_confidence(audio_path, audio_service)
    confidence_label, confidence_score, nlp_feedback, filler_count = evaluation_service.adjust_confidence_with_nlp(
        transcript=transcript,
        base_label=confidence_label,
        base_score=confidence_score,
        audio_path=audio_path
    )
    confidence_time = time.time() - confidence_start

    print(f"\n[3/5] Interview Engine Processing...")
    interview_start = time.time()
    result = interview_engine.submit_answer(transcript, confidence_label, confidence_score)
    interview_time = time.time() - interview_start

    quality_score = result.get('quality_score', 0)
    feedback = result.get('feedback', '')
    is_complete = result.get('is_complete', False)
    is_probe = result.get('is_probe', False)
    next_question = result.get('next_question')
    new_difficulty = result.get('difficulty', 'Basic')
    new_topic = result.get('topic', session_data['topic'])

    current_question_text = ""
    if hasattr(interview_engine, '_pending_display'):
        current_question_text = interview_engine._pending_display
    elif hasattr(interview_engine, '_pending_question') and interview_engine._pending_question:
        current_question_text = interview_engine._pending_question.question

    session_data['answers'].append({
        'question_number': current_q_num,
        'question': current_question_text,
        'transcript': transcript,
        'confidence_label': confidence_label,
        'confidence_score': confidence_score,
        'quality_score': quality_score,
        'feedback': feedback,
        'is_probe': is_probe,
        'difficulty': new_difficulty,
        'topic': new_topic,
        'stt_time': stt_time,
        'confidence_time': confidence_time,
        'interview_time': interview_time,
        'timestamp': time.time()
    })

    if is_complete:
        print(f"\n[4/5] Interview Complete!")
        summary = interview_engine.get_session_summary() if hasattr(interview_engine, 'get_session_summary') else {}
        duration = time.time() - session_data['start_time']

        confidence_scores = [a['confidence_score'] for a in session_data['answers']]
        quality_scores = [a['quality_score'] for a in session_data['answers']]

        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
        avg_quality = np.mean(quality_scores) if quality_scores else 0

        confident_count = sum(1 for a in session_data['answers'] if a.get('confidence_label') == 'confident')
        non_confident_count = sum(1 for a in session_data['answers'] if a.get('confidence_label') == 'non_confident')
        neutral_count = sum(1 for a in session_data['answers'] if a.get('confidence_label') == 'neutral')

        correct_count = sum(1 for a in session_data['answers'] if a.get('quality_score', 0) > 0.7)
        partial_count = sum(1 for a in session_data['answers'] if 0.4 < a.get('quality_score', 0) <= 0.7)
        needs_improvement_count = sum(1 for a in session_data['answers'] if a.get('quality_score', 0) <= 0.4)
        skipped_count = sum(1 for a in session_data['answers'] if a.get('transcript') == '[SKIPPED]')

        confidence_data = [
            {'question': i + 1, 'confidence': a['confidence_score'] * 100, 'label': a['confidence_label']}
            for i, a in enumerate(session_data['answers'])
        ]

        if avg_confidence > 0.7:
            overall_confidence = "High Confidence"
            confidence_color = "#4caf50"
            confidence_icon = "💪"
            confidence_message = "You sounded very confident throughout the interview!"
        elif avg_confidence > 0.4:
            overall_confidence = "Medium Confidence"
            confidence_color = "#ff9800"
            confidence_icon = "😊"
            confidence_message = "You showed good confidence. Keep practicing!"
        else:
            overall_confidence = "Low Confidence"
            confidence_color = "#f44336"
            confidence_icon = "😰"
            confidence_message = "You seemed nervous. Practice more to build confidence!"

        if avg_quality > 0.6:
            overall_performance = "Excellent"
            performance_color = "#4caf50"
            performance_message = "Excellent answers! You have strong knowledge."
        elif avg_quality > 0.3:
            overall_performance = "Good"
            performance_color = "#ff9800"
            performance_message = "Good understanding! Review areas for improvement."
        else:
            overall_performance = "Needs Improvement"
            performance_color = "#f44336"
            performance_message = "Your answers need improvement. Study more."

        report = {
            'completed': True,
            'session_id': session_id,
            'topic': session_data['topic'],
            'total_questions': len(session_data['answers']),
            'duration_minutes': round(duration / 60, 1),
            'overall_confidence': overall_confidence,
            'confidence_color': confidence_color,
            'confidence_icon': confidence_icon,
            'confidence_message': confidence_message,
            'average_confidence_percent': int(avg_confidence * 100),
            'confident_count': confident_count,
            'non_confident_count': non_confident_count,
            'neutral_count': neutral_count,
            'overall_performance': overall_performance,
            'performance_color': performance_color,
            'performance_message': performance_message,
            'average_similarity_percent': int(avg_quality * 100),
            'correct_count': correct_count,
            'partial_count': partial_count,
            'needs_improvement_count': needs_improvement_count,
            'skipped_count': skipped_count,
            'confidence_data': confidence_data,
            'answers': session_data['answers'],
            'topic_coverage': summary.get('topic_coverage', {}),
            'difficulty_distribution': summary.get('difficulty_distribution', {}),
            'strong_areas': summary.get('strong_areas', []),
            'weak_areas': summary.get('weak_areas', []),
            'probes_count': summary.get('total_probes', 0)
        }
        del active_sessions[session_id]
        return jsonify(report)

    if next_question:
        if not is_probe:
            session_data['current_question_number'] += 1

        display_question_number = 'Probe' if is_probe else session_data['current_question_number']

        unique_time = int(time.time() * 1000)
        audio_filename = f"{session_id}_q{session_data['current_question_number']}{'_probe' if is_probe else ''}_{unique_time}.wav"
        audio_path = os.path.join('static/audio', audio_filename)

        import threading
        tts_completed = False

        def generate_tts():
            nonlocal tts_completed
            try:
                audio_service.text_to_speech(next_question, audio_path)
                tts_completed = True
            except Exception as e:
                print(f"  TTS error: {e}")

        tts_thread = threading.Thread(target=generate_tts)
        tts_thread.start()
        tts_thread.join(timeout=80)

        # CRITICAL FIX: Safe tts_time variables to prevent crashing
        if not tts_completed:
            print(f"  ⚠️ TTS timeout after 80s, continuing without audio")
            audio_url = None
            tts_time = 80.0
        else:
            audio_url = f"/static/audio/{audio_filename}"
            tts_time = 0.0

        response_data = {
            'completed': False,
            'next_question': next_question,
            'question_number': display_question_number,
            'total_questions': session_data['total_questions'],
            'audio_url': audio_url,
            'quality_score': float(quality_score),
            'feedback': feedback,
            'is_probe': is_probe,
            'difficulty': new_difficulty,
            'topic': new_topic,
            'confidence_label': confidence_label,
            'confidence_score': float(confidence_score),
            'timing': {
                'stt': round(stt_time, 2),
                'confidence': round(confidence_time, 2),
                'interview': round(interview_time, 2),
                'tts': round(tts_time, 2),
                'total': round(time.time() - overall_start, 2)
            }
        }
        return jsonify(response_data)

    return jsonify({'error': 'No next question available'}), 500


@app.route('/api/skip', methods=['POST'])
def skip_question():
    data = request.json
    session_id = data.get('session_id')

    if session_id not in active_sessions:
        return jsonify({'error': 'Invalid session'}), 400

    session_data = active_sessions[session_id]
    interview_engine = session_data['engine']
    current_q_num = session_data['current_question_number']

    if hasattr(interview_engine, 'session') and interview_engine.session:
        if interview_engine.session.in_probe_phase:
            interview_engine.session.in_probe_phase = False
            interview_engine.session.probe_count = 0
            interview_engine.session.current_main_question_number = 0

    result = interview_engine.submit_answer("skip", "neutral", 0.5)
    quality_score = result.get('quality_score', 0)

    session_data['answers'].append({
        'question_number': current_q_num,
        'question': interview_engine._pending_display if hasattr(interview_engine, '_pending_display') else "",
        'transcript': '[SKIPPED]',
        'confidence_label': 'neutral',
        'confidence_score': 0.5,
        'quality_score': quality_score,
        'feedback': 'Question was skipped',
        'is_probe': result.get('is_probe', False),
        'timestamp': time.time()
    })

    if result.get('is_complete', False):
        summary = interview_engine.get_session_summary() if hasattr(interview_engine, 'get_session_summary') else {}
        duration = time.time() - session_data['start_time']

        confidence_scores = [a['confidence_score'] for a in session_data['answers']]
        quality_scores = [a['quality_score'] for a in session_data['answers']]

        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
        avg_quality = np.mean(quality_scores) if quality_scores else 0

        confident_count = sum(1 for a in session_data['answers'] if a.get('confidence_label') == 'confident')
        non_confident_count = sum(1 for a in session_data['answers'] if a.get('confidence_label') == 'non_confident')
        neutral_count = sum(1 for a in session_data['answers'] if a.get('confidence_label') == 'neutral')

        correct_count = sum(1 for a in session_data['answers'] if a.get('quality_score', 0) > 0.6)
        partial_count = sum(1 for a in session_data['answers'] if 0.3 < a.get('quality_score', 0) <= 0.6)
        needs_improvement_count = sum(1 for a in session_data['answers'] if a.get('quality_score', 0) <= 0.3)
        skipped_count = sum(1 for a in session_data['answers'] if a.get('transcript') == '[SKIPPED]')

        confidence_data = [
            {'question': i + 1, 'confidence': a['confidence_score'] * 100, 'label': a['confidence_label']}
            for i, a in enumerate(session_data['answers'])
        ]

        if avg_confidence > 0.7:
            overall_confidence = "High Confidence"
            confidence_color = "#4caf50"
            confidence_icon = "💪"
            confidence_message = "You sounded very confident throughout the interview!"
        elif avg_confidence > 0.4:
            overall_confidence = "Medium Confidence"
            confidence_color = "#ff9800"
            confidence_icon = "😊"
            confidence_message = "You showed good confidence. Keep practicing!"
        else:
            overall_confidence = "Low Confidence"
            confidence_color = "#f44336"
            confidence_icon = "😰"
            confidence_message = "You seemed nervous. Practice more to build confidence!"

        if avg_quality > 0.6:
            overall_performance = "Excellent"
            performance_color = "#4caf50"
            performance_message = "Excellent answers! You have strong knowledge."
        elif avg_quality > 0.3:
            overall_performance = "Good"
            performance_color = "#ff9800"
            performance_message = "Good understanding! Review areas for improvement."
        else:
            overall_performance = "Needs Improvement"
            performance_color = "#f44336"
            performance_message = "Your answers need improvement. Study more."

        report = {
            'completed': True,
            'session_id': session_id,
            'topic': session_data['topic'],
            'total_questions': len(session_data['answers']),
            'duration_minutes': round(duration / 60, 1),
            'overall_confidence': overall_confidence,
            'confidence_color': confidence_color,
            'confidence_icon': confidence_icon,
            'confidence_message': confidence_message,
            'average_confidence_percent': int(avg_confidence * 100),
            'confident_count': confident_count,
            'non_confident_count': non_confident_count,
            'neutral_count': neutral_count,
            'overall_performance': overall_performance,
            'performance_color': performance_color,
            'performance_message': performance_message,
            'average_similarity_percent': int(avg_quality * 100),
            'correct_count': correct_count,
            'partial_count': partial_count,
            'needs_improvement_count': needs_improvement_count,
            'skipped_count': skipped_count,
            'confidence_data': confidence_data,
            'answers': session_data['answers'],
            'topic_coverage': summary.get('topic_coverage', {}),
            'difficulty_distribution': summary.get('difficulty_distribution', {}),
            'strong_areas': summary.get('strong_areas', []),
            'weak_areas': summary.get('weak_areas', []),
            'probes_count': summary.get('total_probes', 0)
        }
        del active_sessions[session_id]
        return jsonify(report)

    next_question = result.get('next_question')

    if next_question:
        is_probe = result.get('is_probe', False)

        if not is_probe:
            session_data['current_question_number'] += 1

        display_question_number = 'Probe' if is_probe else session_data['current_question_number']

        interview_engine._pending_display = next_question
        if hasattr(interview_engine, '_pending_question'):
            for q in interview_engine.retrieval_engine.dataset:
                if q.question == next_question:
                    interview_engine._pending_question = q
                    break

        unique_time = int(time.time() * 1000)
        audio_filename = f"{session_id}_q{session_data['current_question_number']}{'_probe' if is_probe else ''}_{unique_time}.wav"
        audio_path = os.path.join('static/audio', audio_filename)

        import threading
        tts_completed = False

        def generate_tts():
            nonlocal tts_completed
            try:
                audio_service.text_to_speech(next_question, audio_path)
                tts_completed = True
            except Exception as e:
                pass

        tts_thread = threading.Thread(target=generate_tts)
        tts_thread.start()
        tts_thread.join(timeout=80)

        if not tts_completed:
            audio_url = None
        else:
            audio_url = f"/static/audio/{audio_filename}"

        response_data = {
            'completed': False,
            'next_question': next_question,
            'question_number': display_question_number,
            'total_questions': session_data['total_questions'],
            'audio_url': audio_url,
            'skipped': True,
            'is_probe': is_probe,
            'difficulty': result.get('difficulty', 'Basic'),
            'topic': result.get('topic', session_data['topic']),
            'quality_score': quality_score,
            'feedback': 'Question was skipped'
        }
        return jsonify(response_data)

    return jsonify({'error': 'No next question available'}), 500


@app.route('/api/generate_report', methods=['POST'])
def generate_report():
    data = request.json
    session_id = data.get('session_id')
    if session_id not in active_sessions:
        return jsonify({'error': 'Invalid session'}), 400

    session_data = active_sessions[session_id]

    # Calculate statistics from actual answers
    confidence_scores = []
    quality_scores = []
    confidence_labels = []

    for a in session_data['answers']:
        conf_score = a.get('confidence_score', 0.5)
        if isinstance(conf_score, (int, float)):
            confidence_scores.append(conf_score)
        else:
            confidence_scores.append(0.5)

        qual_score = a.get('quality_score', 0)
        if isinstance(qual_score, (int, float)):
            quality_scores.append(qual_score)
        else:
            quality_scores.append(0)

        confidence_labels.append(a.get('confidence_label', 'neutral'))

    avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
    avg_quality = np.mean(quality_scores) if quality_scores else 0

    confident_count = sum(1 for label in confidence_labels if label == 'confident')
    non_confident_count = sum(1 for label in confidence_labels if label == 'non_confident')
    neutral_count = sum(1 for label in confidence_labels if label == 'neutral')

    correct_count = sum(1 for score in quality_scores if score > 0.6)
    partial_count = sum(1 for score in quality_scores if 0.3 < score <= 0.6)
    needs_improvement_count = sum(1 for score in quality_scores if score <= 0.3)
    skipped_count = sum(1 for a in session_data['answers'] if a.get('transcript') == '[SKIPPED]')

    if avg_confidence > 0.7:
        overall_confidence = "High Confidence"
        confidence_color = "#4caf50"
        confidence_icon = "💪"
        confidence_message = "You sounded very confident throughout the interview!"
    elif avg_confidence > 0.4:
        overall_confidence = "Medium Confidence"
        confidence_color = "#ff9800"
        confidence_icon = "😊"
        confidence_message = "You showed good confidence. Keep practicing!"
    else:
        overall_confidence = "Low Confidence"
        confidence_color = "#f44336"
        confidence_icon = "😰"
        confidence_message = "You seemed nervous. Practice more to build confidence!"

    if avg_quality > 0.6:
        overall_performance = "Excellent"
        performance_color = "#4caf50"
        performance_message = "Excellent answers! You have strong knowledge."
    elif avg_quality > 0.3:
        overall_performance = "Good"
        performance_color = "#ff9800"
        performance_message = "Good understanding! Review areas for improvement."
    else:
        overall_performance = "Needs Improvement"
        performance_color = "#f44336"
        performance_message = "Your answers need improvement. Study more."

    confidence_data = []
    for i, a in enumerate(session_data['answers']):
        conf_score = a.get('confidence_score', 0.5)
        if isinstance(conf_score, (int, float)):
            conf_pct = conf_score * 100
        else:
            conf_pct = 50
        confidence_data.append({
            'question': i + 1,
            'confidence': conf_pct,
            'label': a.get('confidence_label', 'neutral')
        })

    summary = {}
    if hasattr(session_data['engine'], 'get_session_summary'):
        try:
            summary = session_data['engine'].get_session_summary()
        except:
            pass

    report = {
        'session_id': session_id,
        'topic': session_data.get('topic', 'General'),
        'total_questions': len(session_data['answers']),
        'duration_minutes': round((time.time() - session_data.get('start_time', time.time())) / 60, 1),
        'overall_confidence': overall_confidence,
        'confidence_color': confidence_color,
        'confidence_icon': confidence_icon,
        'confidence_message': confidence_message,
        'average_confidence_percent': int(avg_confidence * 100),
        'confident_count': confident_count,
        'non_confident_count': non_confident_count,
        'neutral_count': neutral_count,
        'overall_performance': overall_performance,
        'performance_color': performance_color,
        'performance_message': performance_message,
        'average_similarity_percent': int(avg_quality * 100),
        'correct_count': correct_count,
        'partial_count': partial_count,
        'needs_improvement_count': needs_improvement_count,
        'skipped_count': skipped_count,
        'confidence_data': confidence_data,
        'answers': session_data['answers'],
        'topic_coverage': summary.get('topic_coverage', {}),
        'difficulty_distribution': summary.get('difficulty_distribution', {}),
        'strong_areas': summary.get('strong_areas', []),
        'weak_areas': summary.get('weak_areas', []),
        'probes_count': summary.get('total_probes', 0)
    }

    return jsonify(report)


# if __name__ == '__main__':
#     # 4. The Final Banner
#     banner = """
# ============================================================
# 🎤 AI Mock Interview System - Ready!
# 🌐 Open your browser and go to: http://127.0.0.1:5000
# ============================================================\n"""
#
#     # Because we intercepted standard prints, we use sys.__stdout__
#     # to force this specific text directly to your physical terminal screen.
#     sys.__stdout__.write(banner)
#     sys.__stdout__.flush()
#
#     # Disable Flask's default terminal spam
#     logging.getLogger('werkzeug').disabled = True
#
#     app.run(debug=True, host='0.0.0.0', use_reloader=False)

if __name__ == '__main__':
    banner = """
============================================================
🎤 AI Mock Interview System - Ready!
🌐 Open your browser and go to: http://127.0.0.1:5000
============================================================\n"""

    sys.__stdout__.write(banner)
    sys.__stdout__.flush()

    # Disable Flask's default terminal spam
    logging.getLogger('werkzeug').disabled = True

    app.run(debug=True, host='0.0.0.0', use_reloader=False)