"""
Interview Engine - Session Management, CAT, Answer Evaluation & Reporting
With Probing: ask follow-up probes when user answers are shallow.
"""

import json
import csv
import uuid
import time
import random
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Set
from collections import Counter
import re

# ── Phase 1 / Phase 2 / Retrieval Engine imports ────────────────────────────
from sentence_transformers import SentenceTransformer
from transformers import T5ForConditionalGeneration, T5Tokenizer
from services.RetrievalEngine import RetrievalEngine, RetrievalCandidate, ConversationContext, Question, sanitise_topic_name

# ReportLab for PDF
# try:
#     from reportlab.lib.pagesizes import A4
#     from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
#     from reportlab.lib.units import cm
#     from reportlab.lib import colors
#     from reportlab.platypus import (
#         SimpleDocTemplate, Paragraph, Spacer, Table,
#         TableStyle, HRFlowable, PageBreak
#     )

import matplotlib.pyplot as plt
import io

# ReportLab for PDF
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table,
        TableStyle, HRFlowable, PageBreak, Image as RLImage  # <-- Added Image here
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("⚠️  ReportLab not found. PDF export disabled. Install with: pip install reportlab")


# ============================================================================
# DATA STRUCTURES (extended with probe fields)
# ============================================================================

@dataclass
class QuestionRecord:
    """Full record of a single Q&A exchange in the session"""
    question_number: int
    timestamp: str
    question_text: str
    question_id: int
    topic: str
    difficulty: str
    source: str
    reference_answer: str
    keywords: List[str]

    user_answer: str = ""
    answer_length_words: int = 0
    answer_quality_score: float = 0.0
    quality_components: Dict = field(default_factory=dict)
    keywords_matched: List[str] = field(default_factory=list)
    time_to_answer_seconds: float = 0.0
    retrieval_candidates: int = 0
    generation_time_ms: float = 0.0
    t5_paraphrased: bool = False

    # Probe tracking
    is_probe: bool = False
    parent_main_question_number: int = 0

    # Confidence tracking
    confidence_label: str = "neutral"
    confidence_score: float = 0.5


@dataclass
class SessionStatistics:
    """Aggregated statistics for the full session"""
    total_questions: int = 0
    avg_answer_quality: float = 0.0
    avg_time_per_question: float = 0.0
    difficulty_distribution: Dict[str, int] = field(default_factory=dict)
    topic_coverage: Dict[str, int] = field(default_factory=dict)
    question_types: Dict[str, int] = field(default_factory=dict)
    performance_trend: List[Dict] = field(default_factory=list)
    strong_areas: List[str] = field(default_factory=list)
    weak_areas: List[str] = field(default_factory=list)
    total_probes: int = 0
    probes_per_question: Dict[int, int] = field(default_factory=dict)


@dataclass
class SessionData:
    """Complete session data container"""
    session_id: str
    start_time: str
    end_time: str = ""
    duration_minutes: float = 0.0
    topic_sequence: List[str] = field(default_factory=list)
    questions: List[QuestionRecord] = field(default_factory=list)
    statistics: SessionStatistics = field(default_factory=SessionStatistics)


# ============================================================================
# ANSWER QUALITY EVALUATOR
# ============================================================================

class AnswerEvaluator:
    def __init__(self, embedding_model: SentenceTransformer):
        self.embedding_model = embedding_model
        self.MIN_WORDS = 5
        self.IDEAL_MIN = 15
        self.MAX_WORDS = 200
        self.KEYWORD_BONUS_MAX = 0.15
        self.KEYWORD_BONUS_PER = 0.03

    def evaluate(self, user_answer: str, reference_answer: str, keywords: List[str],
                 reference_embedding: np.ndarray = None) -> Tuple[float, Dict]:
        if not user_answer.strip():
            return 0.0, {"length_gate": 1.0, "semantic_similarity": 0.0, "keyword_bonus": 0.0, "keywords_matched": 0}
        
        length_gate = self._length_gate(user_answer)
        semantic_score = self._semantic_similarity(user_answer, reference_answer, reference_embedding)
        matched_kws = self.get_matched_keywords(user_answer, keywords)
        keyword_bonus = min(len(matched_kws) * self.KEYWORD_BONUS_PER, self.KEYWORD_BONUS_MAX)
        
        base = semantic_score * length_gate
        composite = min(1.0, base + keyword_bonus)
        components = {
            "length_gate": round(length_gate, 3),
            "semantic_similarity": round(semantic_score, 3),
            "keyword_bonus": round(keyword_bonus, 3),
            "keywords_matched": len(matched_kws),
        }
        return round(max(0.0, composite), 3), components

    def get_matched_keywords(self, user_answer: str, keywords: List[str]) -> List[str]:
        answer_lower = user_answer.lower()
        answer_words = re.findall(r'[a-z]+', answer_lower)
        return [kw for kw in keywords if self._match_keyword(kw, answer_lower, answer_words)]

    def _length_gate(self, answer: str) -> float:
        word_count = len(answer.split())
        if word_count < self.MIN_WORDS:
            return 0.0
        if word_count < self.IDEAL_MIN:
            t = (word_count - self.MIN_WORDS) / (self.IDEAL_MIN - self.MIN_WORDS)
            return 0.4 + t * 0.6
        if word_count <= self.MAX_WORDS:
            return 1.0
        return 0.85

    def _match_keyword(self, kw: str, answer_lower: str, answer_words: List[str]) -> bool:
        kw_lower = kw.lower()
        if kw_lower in answer_lower:
            return True
        stem = kw_lower[:5]
        if len(stem) >= 4 and any(w.startswith(stem) for w in answer_words):
            return True
        return False

    def _semantic_similarity(self, user_answer: str, reference_answer: str,
                             reference_embedding: np.ndarray = None) -> float:
        if not reference_answer.strip():
            return 0.5
        try:
            user_emb = self.embedding_model.encode(user_answer)
            if reference_embedding is not None and len(reference_embedding) > 0:
                ref_emb = reference_embedding
            else:
                ref_emb = self.embedding_model.encode(reference_answer)
            l2_dist = float(np.linalg.norm(user_emb - ref_emb))
            MAX_L2 = 2.0
            sim = 1.0 - min(l2_dist / MAX_L2, 1.0)
            return max(0.0, sim)
        except Exception:
            return 0.5


# ============================================================================
# ADAPTIVE DIFFICULTY CONTROLLER
# ============================================================================

class AdaptiveDifficultyController:
    LEVELS = ['Basic', 'Intermediate', 'Advanced']
    WINDOW = 3
    UP_THR = 0.75
    DOWN_THR = 0.35
    
    def __init__(self, starting_level: str = 'Basic'):
        self.current_level = starting_level
        self.score_history: List[float] = []
    
    def update(self, quality_score: float) -> str:
        self.score_history.append(quality_score)
        recent = self.score_history[-self.WINDOW:]
        avg = sum(recent) / len(recent)
        idx = self.LEVELS.index(self.current_level)
        if avg > self.UP_THR and idx < len(self.LEVELS) - 1:
            self.current_level = self.LEVELS[idx + 1]
        elif avg < self.DOWN_THR and idx > 0:
            self.current_level = self.LEVELS[idx - 1]
        return self.current_level
    
    def get_current_level(self) -> str:
        return self.current_level
    
    def get_stage(self, question_count: int, max_questions: int = 20) -> str:
        early_end = max(2, int(max_questions * 0.25))
        mid_end = max(4, int(max_questions * 0.75))
        if question_count <= early_end:
            return 'early'
        if question_count <= mid_end:
            return 'mid'
        return 'late'


# ============================================================================
# T5 QUESTION PARAPHRASER
# ============================================================================

class T5QuestionParaphraser:
    PROMPT_TEMPLATE = (
        "Rephrase this interview question naturally, "
        "keeping all technical terms exactly as written.\n\n"
        "Topic: {topic}\n"
        "Difficulty: {level}\n"
        "Original Question: {question}\n\n"
        "Write a rephrased version of this question:"
    )
    
    # def __init__(self, model_path: str, device: str = 'cpu'):
    #     print(f"🤖 Loading T5 model from {model_path}...")
    #     self.tokenizer = T5Tokenizer.from_pretrained(model_path)
    #     self.model = T5ForConditionalGeneration.from_pretrained(model_path)
    #     self.model.to(device)
    #     self.model.eval()
    #     self.device = device
    #     self.last_prompt = ""
    #     print(f"✅ T5 model loaded on {device}")

    def __init__(self, model_path: str, device: str = 'cpu'):
        print(f"🤖 Loading T5 model from {model_path}...")
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        # Force CPU for T5 to avoid DirectML uint8_t overflow errors
        self.model.to('cpu')
        self.device = 'cpu'
        self.model.eval()
        self.last_prompt = ""
        print(f"✅ T5 model loaded on {self.device}")

    def paraphrase(self, topic: str, prev_question: str, user_answer: str,
                   ref_question: str, ref_answer: str, level: str = 'Basic',
                   max_new_tokens: int = 48) -> str:
        prompt = self.PROMPT_TEMPLATE.format(
            topic=topic,
            level=level,
            question=' '.join(ref_question.split()[:30]),
        )
        self.last_prompt = prompt
        try:
            inputs = self.tokenizer(prompt, return_tensors='pt',
                                    max_length=512, truncation=True).to(self.device)
            import torch
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.92,
                    top_k=50,
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.3
                )
            generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            
            def _norm(t):
                return re.sub(r'[^a-z0-9 ]', '', t.lower().strip())
            gen_norm = _norm(generated)
            ref_norm = _norm(ref_question)
            copied = gen_norm == ref_norm
            trivial = len(generated.split()) < 4
            
            if not trivial and not copied:
                if not generated.endswith('?'):
                    generated += '?'
                return generated
            if self.last_prompt:
                reason = 'exact copy of original' if copied else 'trivial output'
                print(f"⚠️  T5 collapse ({reason}) — using reference question.")
        except Exception as e:
            print(f"⚠️  T5 generation failed: {e}. Using reference question.")
        return ref_question


# ============================================================================
# SESSION MANAGER
# ============================================================================

class SessionManager:
    def __init__(self, max_questions: int = 20):
        self.max_questions = max_questions
        self.session_data = SessionData(
            session_id=f"sess_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            start_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        self._start_ts = time.time()
        # Probe tracking
        self.probe_count = 0
        self.in_probe_phase = False
        self.current_main_question_number = 0

    def start(self):
        print(f"\n📋 Session started: {self.session_data.session_id}")

    def close(self):
        self.session_data.end_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.session_data.duration_minutes = round((time.time() - self._start_ts) / 60, 2)
        self._compute_statistics()
        print(f"\n📋 Session closed: {self.session_data.session_id}")

    def is_complete(self) -> bool:
        """Check if we've reached the maximum number of MAIN questions (excluding probes)"""
        main_questions = [q for q in self.session_data.questions if not q.is_probe]
        return len(main_questions) >= self.max_questions
    
    def get_main_questions_count(self) -> int:
        """Get count of main questions asked (excluding probes)"""
        return len([q for q in self.session_data.questions if not q.is_probe])

    def log_question(self, question: Question, source: str, retrieval_candidates: int = 0,
                     generation_time_ms: float = 0.0, t5_paraphrased: bool = False,
                     display_text: str = "", is_probe: bool = False,
                     parent_main_question_number: int = 0) -> QuestionRecord:
        record = QuestionRecord(
            question_number=len(self.session_data.questions) + 1,
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            question_text=display_text or question.question,
            question_id=question.id,
            topic=question.topic,
            difficulty=question.level,
            source=source,
            reference_answer=question.answer,
            keywords=question.keywords,
            retrieval_candidates=retrieval_candidates,
            generation_time_ms=generation_time_ms,
            t5_paraphrased=t5_paraphrased,
            is_probe=is_probe,
            parent_main_question_number=parent_main_question_number
        )
        self.session_data.questions.append(record)
        if not is_probe:
            self.session_data.topic_sequence.append(question.topic)
        return record

    # def log_answer(self, record: QuestionRecord, user_answer: str, quality_score: float,
    #                quality_components: Dict, keywords_matched: List[str], time_to_answer: float):
    def log_answer(self, record: QuestionRecord, user_answer: str, quality_score: float,
                   quality_components: Dict, keywords_matched: List[str], time_to_answer: float,
                   confidence_label: str = "neutral", confidence_score: float = 0.5):
        record.user_answer = user_answer
        record.answer_length_words = len(user_answer.split())
        record.answer_quality_score = quality_score
        record.quality_components = quality_components
        record.keywords_matched = keywords_matched
        record.time_to_answer_seconds = round(time_to_answer, 2)
        record.confidence_label = confidence_label
        record.confidence_score = confidence_score

    def save_json(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        def _default(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if hasattr(obj, '__dict__'):
                return obj.__dict__
            return str(obj)
        data = {
            "session_id": self.session_data.session_id,
            "start_time": self.session_data.start_time,
            "end_time": self.session_data.end_time,
            "duration_minutes": self.session_data.duration_minutes,
            "topic_sequence": self.session_data.topic_sequence,
            "questions": [asdict(q) for q in self.session_data.questions],
            "statistics": asdict(self.session_data.statistics)
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=_default)
        print(f"✅ JSON report saved: {path}")

    def save_csv(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            'question_number', 'timestamp', 'topic', 'difficulty',
            'question_text', 'user_answer', 'answer_quality_score',
            'keywords_matched', 'time_to_answer_seconds', 'source', 'is_probe'
        ]
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for q in self.session_data.questions:
                writer.writerow({
                    'question_number': q.question_number,
                    'timestamp': q.timestamp,
                    'topic': q.topic,
                    'difficulty': q.difficulty,
                    'question_text': q.question_text,
                    'user_answer': q.user_answer,
                    'answer_quality_score': q.answer_quality_score,
                    'keywords_matched': ', '.join(q.keywords_matched),
                    'time_to_answer_seconds': q.time_to_answer_seconds,
                    'source': q.source,
                    'is_probe': q.is_probe
                })
        print(f"✅ CSV report saved: {path}")

    def save_pdf(self, path: str):
        if not PDF_AVAILABLE:
            print("❌ PDF export unavailable (install reportlab).")
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        stats = self.session_data.statistics
        doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story = []
        
        DARK_BLUE = colors.HexColor('#1a3c5e')
        MID_BLUE = colors.HexColor('#2e6da4')
        LIGHT_GREY = colors.HexColor('#f0f4f8')
        GREEN = colors.HexColor('#27ae60')
        ORANGE = colors.HexColor('#e67e22')
        RED = colors.HexColor('#c0392b')
        
        h1 = ParagraphStyle('H1', parent=styles['Heading1'], textColor=DARK_BLUE, fontSize=20, spaceAfter=6)
        h2 = ParagraphStyle('H2', parent=styles['Heading2'], textColor=MID_BLUE, fontSize=13, spaceAfter=4)
        body = ParagraphStyle('Body', parent=styles['Normal'], fontSize=9, leading=14)
        small = ParagraphStyle('Small', parent=styles['Normal'], fontSize=8, leading=12, textColor=colors.grey)
        
        def score_color(s):
            if s >= 0.70: return GREEN
            if s >= 0.40: return ORANGE
            return RED
        
        def pct(s):
            return f"{int(s * 100)}%"
        
        story.append(Paragraph("INTERVIEW SIMULATION REPORT", h1))
        story.append(Paragraph(f"Session ID: {self.session_data.session_id}", small))
        story.append(HRFlowable(width="100%", thickness=1, color=MID_BLUE))
        story.append(Spacer(1, 0.3*cm))
        
        story.append(Paragraph("OVERVIEW", h2))
        overview_data = [
            ["Date", self.session_data.start_time],
            ["Duration", f"{self.session_data.duration_minutes} minutes"],
            ["Total Questions", str(stats.total_questions)],
            ["Average Score", pct(stats.avg_answer_quality)],
            ["Avg Time/Question", f"{stats.avg_time_per_question:.1f} s"],
            ["Total Probes", str(stats.total_probes)],
        ]
        t = Table(overview_data, colWidths=[5*cm, 10*cm])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (0,-1), LIGHT_GREY),
            ('TEXTCOLOR', (0,0), (0,-1), DARK_BLUE),
            ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 9),
            ('ROWBACKGROUNDS', (1,0), (-1,-1), [colors.white, LIGHT_GREY]),
            ('GRID', (0,0), (-1,-1), 0.3, colors.lightgrey),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.4*cm))
        
        if stats.performance_trend:
            story.append(Paragraph("PERFORMANCE TREND", h2))
            trend_headers = [["Question Range", "Avg Quality", "Assessment"]]
            trend_rows = []
            for entry in stats.performance_trend:
                s = entry['avg_quality']
                label = "Strong" if s >= 0.70 else ("Satisfactory" if s >= 0.40 else "Needs Work")
                trend_rows.append([entry['question_range'], pct(s), label])
            trend_data = trend_headers + trend_rows
            t2 = Table(trend_data, colWidths=[5*cm, 4*cm, 6*cm])
            t2.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), DARK_BLUE),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                ('FONTSIZE', (0,0), (-1,-1), 9),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, LIGHT_GREY]),
                ('GRID', (0,0), (-1,-1), 0.3, colors.lightgrey),
                ('ALIGN', (1,0), (-1,-1), 'CENTER'),
                ('TOPPADDING', (0,0), (-1,-1), 4),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ]))
            story.append(t2)
            story.append(Spacer(1, 0.4*cm))
        
        story.append(Paragraph("TOPICS COVERED", h2))
        tc_data = [["Topic", "Questions", "Share"]]
        for topic, count in sorted(stats.topic_coverage.items(), key=lambda x: -x[1]):
            share = pct(count / stats.total_questions) if stats.total_questions else "0%"
            tc_data.append([topic, str(count), share])
        t3 = Table(tc_data, colWidths=[8*cm, 3*cm, 4*cm])
        t3.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), DARK_BLUE),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 9),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, LIGHT_GREY]),
            ('GRID', (0,0), (-1,-1), 0.3, colors.lightgrey),
            ('ALIGN', (1,0), (-1,-1), 'CENTER'),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ]))
        story.append(t3)
        story.append(Spacer(1, 0.4*cm))
        
        if stats.strong_areas or stats.weak_areas:
            story.append(Paragraph("RECOMMENDATIONS", h2))
            if stats.strong_areas:
                story.append(Paragraph(f"<b>Strong areas:</b> {', '.join(stats.strong_areas)}", body))
            if stats.weak_areas:
                story.append(Paragraph(f"<b>Areas for improvement:</b> {', '.join(stats.weak_areas)}", body))
            story.append(Spacer(1, 0.4*cm))

        story.append(PageBreak())
        story.append(Paragraph("CONFIDENCE ANALYSIS", h2))

        q_nums = []
        conf_scores = []

        # for q in self.session_data.questions:
        #     display_num = f"Q{q.question_number}" + (" (P)" if q.is_probe else "")
        #     q_nums.append(display_num)
        #
        #     label = getattr(q, 'confidence_label', 'neutral')
        #     if label == 'confident':
        #         val = 3
        #     elif label == 'neutral':
        #         val = 2
        #     else:
        #         val = 1
        #
        #     conf_scores.append(val)

        for q in self.session_data.questions:
            display_num = f"Q{q.question_number}" + (" (P)" if q.is_probe else "")
            q_nums.append(display_num)

            # --- Use strict numeric thresholds for the PDF graph ---
            score = getattr(q, 'confidence_score', 0.5)
            if score >= 0.70:
                val = 3  # Plot at 'Confident'
            elif score < 0.40:
                val = 1  # Plot at 'Low Confidence'
            else:
                val = 2  # Plot at 'Neutral'

            conf_scores.append(val)

        if q_nums:
            plt.figure(figsize=(8, 4))
            plt.plot(q_nums, conf_scores, marker='o', linestyle='-', color='#2e6da4', linewidth=2, markersize=8)
            plt.yticks([1, 2, 3], ['Low Confidence', 'Neutral', 'Confident'])
            plt.ylim(0.5, 3.5)
            plt.title('Vocal Confidence Throughout Interview', fontsize=12, pad=15)
            plt.xlabel('Questions', fontsize=10)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.xticks(rotation=45 if len(q_nums) > 10 else 0)
            plt.tight_layout()

            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=150)
            img_buffer.seek(0)
            plt.close()

            chart_img = RLImage(img_buffer, width=15 * cm, height=7.5 * cm)
            story.append(chart_img)
            story.append(Spacer(1, 1.0 * cm))

        # story.append(PageBreak())
        story.append(Paragraph("DETAILED QUESTIONS & ANSWERS", h2))
        story.append(HRFlowable(width="100%", thickness=0.5, color=MID_BLUE))
        story.append(Spacer(1, 0.3*cm))
        
        for q in self.session_data.questions:
            sc = q.answer_quality_score
            label = "Strong" if sc >= 0.70 else ("Satisfactory" if sc >= 0.40 else "Needs Work")
            header = f"Q{q.question_number}  [{q.difficulty} – {q.topic}]  Score: {pct(sc)} ({label})"
            if q.is_probe:
                header += f"  [Probe on Q{q.parent_main_question_number}]"
            story.append(Paragraph(header,
                ParagraphStyle('QH', parent=styles['Normal'],
                               textColor=score_color(sc),
                               fontName='Helvetica-Bold', fontSize=9)))
            # story.append(Paragraph(f"<b>Q:</b> {q.question_text}", body))
            # user_ans = q.user_answer if q.user_answer else "<i>No answer recorded</i>"
            # story.append(Paragraph(f"<b>A:</b> {user_ans}", body))
            # if q.keywords_matched:
            #     story.append(Paragraph(f"<b>Keywords matched:</b> {', '.join(q.keywords_matched)}", small))

            story.append(Paragraph(f"<b>Q:</b> {q.question_text}", body))
            user_ans = q.user_answer if q.user_answer else "<i>No answer recorded</i>"
            story.append(Paragraph(f"<b>Your Answer:</b> {user_ans}", body))

            #Add the expected reference answer ---
            ref_ans = q.reference_answer if q.reference_answer else "<i>No reference answer available</i>"
            story.append(Paragraph(f"<b>Expected Answer:</b> <font color='#555555'>{ref_ans}</font>", body))


            if q.keywords_matched:
                story.append(Paragraph(f"<b>Keywords matched:</b> {', '.join(q.keywords_matched)}", small))

            story.append(Paragraph(f"<b>Time:</b> {q.time_to_answer_seconds}s  |  <b>Source:</b> {q.source}", small))
            story.append(Spacer(1, 0.25*cm))
            story.append(HRFlowable(width="100%", thickness=0.3, color=colors.lightgrey))
            story.append(Spacer(1, 0.15*cm))
        
        doc.build(story)
        print(f"✅ PDF report saved: {path}")

    def _compute_statistics(self):
        qs = self.session_data.questions
        if not qs:
            return
        stats = self.session_data.statistics
        main_qs = [q for q in qs if not q.is_probe]
        scores = [q.answer_quality_score for q in main_qs]
        stats.total_questions = len(main_qs)
        stats.avg_answer_quality = round(sum(scores) / len(scores), 3) if scores else 0.0
        stats.avg_time_per_question = round(sum(q.time_to_answer_seconds for q in main_qs) / len(main_qs), 2) if main_qs else 0.0
        stats.difficulty_distribution = dict(Counter(q.difficulty for q in main_qs))
        stats.topic_coverage = dict(Counter(q.topic for q in main_qs))
        stats.question_types = dict(Counter(self._classify_question_type(q.question_text) for q in main_qs))
        
        for start in range(0, len(main_qs), 5):
            window = main_qs[start:start+5]
            avg = round(sum(w.answer_quality_score for w in window) / len(window), 3)
            stats.performance_trend.append({"question_range": f"{start+1}-{start+len(window)}", "avg_quality": avg})
        
        topic_scores: Dict[str, List[float]] = {}
        for q in main_qs:
            topic_scores.setdefault(q.topic, []).append(q.answer_quality_score)
        topic_avgs = {t: sum(s)/len(s) for t, s in topic_scores.items()}
        stats.strong_areas = [t for t, a in topic_avgs.items() if a >= 0.65]
        stats.weak_areas = [t for t, a in topic_avgs.items() if a < 0.45]
        
        stats.total_probes = sum(1 for q in qs if q.is_probe)
        probe_counts = {}
        for q in qs:
            if q.is_probe and q.parent_main_question_number > 0:
                probe_counts[q.parent_main_question_number] = probe_counts.get(q.parent_main_question_number, 0) + 1
        stats.probes_per_question = probe_counts

    @staticmethod
    def _classify_question_type(question: str) -> str:
        q = question.lower().strip()
        if any(q.startswith(p) for p in ('what is', 'define', 'what are')):
            return 'definition'
        if any(p in q for p in ('how do', 'how to', 'how can')):
            return 'procedure'
        if any(p in q for p in ('difference', 'compare', 'vs', 'versus')):
            return 'comparison'
        if any(p in q for p in ('when would', 'when should', 'in what')):
            return 'scenario'
        if any(p in q for p in ('why', 'explain', 'what happens')):
            return 'analysis'
        return 'general'


# ============================================================================
# INTERVIEW ENGINE (Main Orchestrator)
# ============================================================================

class InterviewEngine:
    VALID_TOPICS = ["Core Python", "Python Ecosystem", "Data Science", "Machine Learning", "Deep Learning & NLP", "Databases & Systems"]
    SKIP_PHRASES = {'skip', 'dont know', "don't know", 'idk', 'pass', 'next', '?'}
    
    _ANCHOR_SUBTOPICS = {
        "Core Python": ["Core Python", "Python"],
        "Python Ecosystem": ["Python Ecosystem", "OOP", "DSA"],
        "Data Science": ["Data Science", "Statistics"],
        "Machine Learning": ["Machine Learning"],
        "Deep Learning & NLP": ["Deep Learning", "Natural Language Processing"],
        "Databases & Systems": ["DBMS", "SQL", "OS"],
    }
    
    PHASE_SUBTOPICS = {
        1: {"allowed": ["Core Python", "Python"], "preferred": ["Core Python", "Python"], "label": "Core Python"},
        2: {"allowed": ["Python Ecosystem", "OOP", "DSA", "NumPy", "Pandas", "Flask / FastAPI", "JSON", "gTTS (Google Text-to-Speech)"],
            "preferred": ["Python Ecosystem", "OOP", "DSA", "NumPy", "Pandas"], "label": "Python Ecosystem"},
        3: {"allowed": ["Machine Learning", "Data Science", "Statistics", "Deep Learning & NLP", "Deep Learning",
                        "Natural Language Processing", "NLP", "ML Theory", "Computer Vision", "Databases & Systems"],
            "preferred": ["Machine Learning", "Data Science"], "label": "ML & Data Science"},
    }
    _PHASE_BOUNDARIES = {10: (3, 7), 20: (7, 15)}

    def __init__(self, dataset_path: str = 'training_data/dataset_processed.json',
                 indices_dir: str = 'models/indices', t5_model_path: str = 'models/best_model',
                 embedding_model_name: str = 'all-MiniLM-L6-v2', max_questions: int = 20,
                 use_t5: bool = True, device: str = 'cpu', reports_dir: str = 'reports',
                 verbose_retrieval: bool = False, verbose_t5: bool = False):
        
        self.max_questions = max_questions
        self.reports_dir = reports_dir
        self.use_t5 = use_t5
        self.verbose_retrieval = verbose_retrieval
        self.verbose_t5 = verbose_t5
        
        # LOWERED PROBE THRESHOLDS - only probe for very weak answers
        self.probe_weak_threshold = 0.35    # Was 0.45 - only probe if VERY weak
        self.probe_partial_threshold = 0.45  # Was 0.65 - much lower
        self.max_probes_per_main = 1         # Only ONE probe per main question
        self.probe_exit_threshold = 0.50     # Exit probe if quality >= 50%

        print("\n" + "="*60)
        print("🚀 Initialising Interview Engine")
        print("="*60)
        
        print(f"\n📡 Loading embedding model: {embedding_model_name}")
        self.embedder = SentenceTransformer(embedding_model_name)
        
        self.retrieval_engine = RetrievalEngine(indices_dir=indices_dir, dataset_file=dataset_path, embedding_model=self.embedder)
        self.evaluator = AnswerEvaluator(self.embedder)
        
        if use_t5:
            try:
                self.paraphraser = T5QuestionParaphraser(t5_model_path, device='cpu')
            except Exception as e:
                print(f"⚠️  T5 load failed ({e}). Continuing without paraphrasing.")
                self.paraphraser = None
        else:
            self.paraphraser = None
        
        self.session: Optional[SessionManager] = None
        self.cat: Optional[AdaptiveDifficultyController] = None
        self._q_answer_start: float = 0.0
        self._pending_question: Optional[Question] = None
        self._pending_display: str = ""
        self._pending_source: str = ""
        self._pending_n_cands: int = 0
        self._pending_gen_ms: float = 0.0
        self._pending_t5: bool = False
        self._asked_texts: Set[str] = set()
        self._global_usage: Dict[int, int] = {}
        self._context: Optional[ConversationContext] = None
        self._session_start_topic: str = ""
        
        print("\n✅ Interview Engine ready!\n")

    def start_interview(self, topic: str = "Core Python", starting_difficulty: str = "Basic") -> str:
        if topic not in self.VALID_TOPICS:
            remapped = next((t for t in self.VALID_TOPICS if topic.lower() in t.lower() or t.lower() in topic.lower()), self.VALID_TOPICS[0])
            print(f"⚠️  Topic '{topic}' not in consolidated topic list. Remapping to: '{remapped}'")
            topic = remapped
        
        self.session = SessionManager(self.max_questions)
        self.session.start()
        self.cat = AdaptiveDifficultyController(starting_difficulty)
        
        self._context = ConversationContext(
            current_topic=topic, current_question="", user_answer="", question_count=0,
            asked_questions=set(), topic_sequence=[], difficulty_trajectory=[],
            recent_questions=[], question_usage_frequency=dict(self._global_usage)
        )
        
        self._asked_texts.clear()
        self._session_start_topic = topic
        
        starter = self._get_starter_question(topic, starting_difficulty)
        display_text = starter.question
        
        self._context.current_question = display_text
        self._context.current_topic = starter.topic
        
        self._pending_question = starter
        self._pending_display = display_text
        self._pending_source = 'starter_pool'
        self._pending_n_cands = 0
        self._pending_gen_ms = 0.0
        self._pending_t5 = False
        self._q_answer_start = time.time()
        
        self._update_context_asked(starter)
        self._asked_texts.add(self.retrieval_engine._normalize_text(display_text))
        
        return display_text

    #def submit_answer(self, user_answer: str) -> Dict:
    def submit_answer(self, user_answer: str, confidence_label: str = "neutral",
                          confidence_score: float = 0.5) -> Dict:
        if self.session is None:
            raise RuntimeError("Call start_interview() before submit_answer().")
        
        time_taken = time.time() - self._q_answer_start
        is_skip = user_answer.strip().lower() in self.SKIP_PHRASES
        
        # Determine record - get the current pending question
        current_question = self._pending_question
        
        # Log the question if not already logged (for main questions)
        if not self.session.in_probe_phase:
            record = self.session.log_question(
                question=current_question,
                source=self._pending_source,
                retrieval_candidates=self._pending_n_cands,
                generation_time_ms=self._pending_gen_ms,
                t5_paraphrased=self._pending_t5,
                display_text=self._pending_display,
                is_probe=False,
                parent_main_question_number=self.session.current_main_question_number
            )
        else:
            # In probe phase, use the last question record
            record = self.session.session_data.questions[-1]
        
        # Evaluate answer
        if is_skip:
            quality = 0.0
            components = {"length_gate": 0.0, "semantic_similarity": 0.0, "keyword_bonus": 0.0}
            matched_kw = []
            feedback = f"Question skipped. Reference keywords: {', '.join(record.keywords[:5])}"
        else:
            ref_emb = current_question.embedding if (current_question is not None and len(current_question.embedding) > 0) else None
            quality, components = self.evaluator.evaluate(
                user_answer, record.reference_answer, record.keywords, reference_embedding=ref_emb
            )
            matched_kw = self.evaluator.get_matched_keywords(user_answer, record.keywords)
            feedback = self._build_feedback(quality, matched_kw, record.keywords)
        
        # self.session.log_answer(record, "[SKIPPED]" if is_skip else user_answer, quality, components, matched_kw, time_taken)
        self.session.log_answer(record, "[SKIPPED]" if is_skip else user_answer, quality, components, matched_kw,
                                time_taken, confidence_label, confidence_score)
        
        # Update CAT
        cat_score = 0.5 if is_skip else quality
        new_difficulty = self.cat.update(cat_score)
        self._context.difficulty_trajectory.append(new_difficulty)
        
        # Get MAIN questions count (excluding probes)
        main_questions_answered = self.session.get_main_questions_count()
        print(f"\n📊 MAIN QUESTIONS ANSWERED: {main_questions_answered}/{self.max_questions}")
        
        # ========== PROBE HANDLING ==========
        print(f"\n🔍 PROBE CHECK: quality={quality:.2f}, in_probe_phase={self.session.in_probe_phase}, probe_count={self.session.probe_count}")
        
        # Case 1: We are in probe phase (answering a probe)
        if self.session.in_probe_phase:
            # Exit probe phase if quality is decent OR max probes reached
            if quality >= self.probe_exit_threshold or self.session.probe_count >= self.max_probes_per_main:
                print(f"   ✅ Exiting probe phase (quality={quality:.2f} >= {self.probe_exit_threshold} or max probes reached)")
                self.session.in_probe_phase = False
                self.session.probe_count = 0
                self.session.current_main_question_number = 0
                # Continue to retrieve next main question (will fall through)
            else:
                # Ask another probe - but only if we haven't hit max
                if self.session.probe_count < self.max_probes_per_main:
                    print(f"   🔍 Asking another probe (quality={quality:.2f} < {self.probe_exit_threshold})")
                    probe_question = self._generate_probe()
                    if probe_question:
                        self.session.probe_count += 1
                        probe_record = self.session.log_question(
                            question=probe_question,
                            source="probe_retrieval",
                            retrieval_candidates=0,
                            generation_time_ms=0,
                            t5_paraphrased=False,
                            display_text=probe_question.question,
                            is_probe=True,
                            parent_main_question_number=record.question_number
                        )
                        self._pending_question = probe_question
                        self._pending_display = probe_question.question
                        self._pending_source = "probe_retrieval"
                        self._pending_n_cands = 0
                        self._pending_gen_ms = 0
                        self._pending_t5 = False
                        self._q_answer_start = time.time()
                        return {
                            "next_question": probe_question.question,
                            "quality_score": quality,
                            "feedback": feedback,
                            "skipped": is_skip,
                            "is_complete": False,
                            "is_probe": True,
                            "difficulty": new_difficulty,
                            "topic": probe_question.topic
                        }
                else:
                    print(f"   ⚠️ Max probes reached ({self.max_probes_per_main}), exiting probe phase")
                    self.session.in_probe_phase = False
                    self.session.probe_count = 0
        
        # Case 2: We just answered a main question, check if we need to probe
        if not self.session.in_probe_phase and not is_skip:
            need_probe = False
            # Only trigger probe for VERY weak answers (below 35%)
            if quality < self.probe_weak_threshold:
                need_probe = True
                print(f"   🔍 Weak answer (quality={quality:.2f} < {self.probe_weak_threshold}) → TRIGGERING PROBE")
            elif quality < self.probe_partial_threshold and self.session.probe_count == 0:
                need_probe = True
                print(f"   🔍 Partial answer (quality={quality:.2f} < {self.probe_partial_threshold}) → TRIGGERING PROBE")
            
            if need_probe:
                self.session.in_probe_phase = True
                self.session.current_main_question_number = record.question_number
                self.session.probe_count = 0
                
                probe_question = self._generate_probe()
                if probe_question:
                    self.session.probe_count = 1
                    probe_record = self.session.log_question(
                        question=probe_question,
                        source="probe_retrieval",
                        retrieval_candidates=0,
                        generation_time_ms=0,
                        t5_paraphrased=False,
                        display_text=probe_question.question,
                        is_probe=True,
                        parent_main_question_number=record.question_number
                    )
                    self._pending_question = probe_question
                    self._pending_display = probe_question.question
                    self._pending_source = "probe_retrieval"
                    self._pending_n_cands = 0
                    self._pending_gen_ms = 0
                    self._pending_t5 = False
                    self._q_answer_start = time.time()
                    return {
                        "next_question": probe_question.question,
                        "quality_score": quality,
                        "feedback": feedback,
                        "skipped": is_skip,
                        "is_complete": False,
                        "is_probe": True,
                        "difficulty": new_difficulty,
                        "topic": probe_question.topic
                    }
        
        # ========== RETRIEVE NEXT MAIN QUESTION ==========
        # Check if we've reached the MAIN question limit
        if main_questions_answered >= self.max_questions:
            print(f"✅ Interview complete! Main questions: {main_questions_answered}/{self.max_questions}")
            self.session.close()
            self._save_reports()
            return {
                "next_question": None,
                "quality_score": quality,
                "feedback": feedback,
                "skipped": is_skip,
                "is_complete": True,
                "session_id": self.session.session_data.session_id
            }
        
        # Get next main question
        display_text = self._retrieve_next_main_question(new_difficulty, record)
        self._q_answer_start = time.time()

        return {
            "next_question": display_text,
            "quality_score": quality,
            "feedback": feedback,
            "skipped": is_skip,
            "is_complete": False,
            "is_probe": False,
            "difficulty": new_difficulty,
            "topic": self._pending_question.topic if self._pending_question else "General"
        }

    def _generate_probe(self) -> Optional[Question]:
        """Generate a probing question on the same concept - avoid repeats"""
        # Find the last main question
        main_q_record = None
        for q in reversed(self.session.session_data.questions):
            if not q.is_probe:
                main_q_record = q
                break
        
        if main_q_record is None:
            main_q = self._pending_question
        else:
            main_q = self.retrieval_engine.question_by_id.get(main_q_record.question_id, self._pending_question)
        
        if main_q is None:
            print("⚠️  Cannot generate probe: no main question found")
            return None
        
        print(f"   🔍 Generating probe for main question: {main_q.question[:60]}...")
        
        # Get previously asked probe questions for this main question
        asked_probes = set()
        for q in self.session.session_data.questions:
            if q.is_probe and q.parent_main_question_number == main_q.id:
                asked_probes.add(q.question_text)
        
        # Search in topic-specific index for a more detailed question
        topic_idx_name = f"topic_{sanitise_topic_name(main_q.topic)}"
        if topic_idx_name in self.retrieval_engine.indices:
            # Build query for deeper question
            probe_query = f"{main_q.topic} {main_q.question} more details deeper explanation"
            query_emb = self.embedder.encode(probe_query).reshape(1, -1).astype('float32')
            
            index = self.retrieval_engine.indices[topic_idx_name]
            meta = self.retrieval_engine.metadata[topic_idx_name]
            distances, indices = index.search(query_emb, k=15)  # Get more candidates
            
            candidates = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx < len(meta['question_ids']):
                    q_id = meta['question_ids'][idx]
                    if q_id in self.retrieval_engine.question_by_id:
                        q_obj = self.retrieval_engine.question_by_id[q_id]
                        # Skip the main question and already asked probes
                        if q_obj.id != main_q.id and q_obj.question not in asked_probes:
                            candidates.append((dist, q_obj))
            
            if candidates:
                # Take the best candidate that's not already asked
                best = min(candidates, key=lambda x: x[0])[1]
                print(f"   ✅ Found probe: {best.question[:60]}...")
                return best
        
        # Fallback: get any question from same topic that hasn't been asked
        same_topic = [q for q in self.retrieval_engine.dataset 
                      if q.topic == main_q.topic 
                      and q.id != main_q.id
                      and q.question not in asked_probes]
        if same_topic:
            probe = random.choice(same_topic)
            print(f"   ✅ Fallback probe: {probe.question[:60]}...")
            return probe
        
        print("   ⚠️  No probe candidates found")
        return None

    # Map fine-grained topics to sub-topic cluster labels for within-phase rotation.
    SUBTOPIC_CLUSTERS = {
        "OOP": "OOP", "DSA": "DSA",
        "NumPy": "NumPy", "Pandas": "Pandas",
        "Flask / FastAPI": "Flask", "Flask/FastAPI": "Flask",
        "JSON": "Flask", "gTTS (Google Text-to-Speech)": "Flask",
        "Core Python": "Core", "Python": "Core",
        "Python Ecosystem": "PE",
        "Machine Learning": "ML", "ML Theory": "ML",
        "Data Science": "DS", "Statistics": "DS",
        "Deep Learning": "DL", "Natural Language Processing": "DL",
        "NLP": "DL", "Computer Vision": "DL",
    }
    MAX_SUBTOPIC_REPEAT = 2

    def _retrieve_next_main_question(self, target_difficulty: str, answered_record: QuestionRecord) -> str:
        """Retrieve the next main question using the full retrieval pipeline."""
        q_num = len(self.session.session_data.questions)
        current_phase = self._get_phase(q_num + 1)
        phase_info = self.PHASE_SUBTOPICS[current_phase]
        allowed   = phase_info["allowed"]
        preferred = phase_info["preferred"]

        answered_topic = answered_record.topic

        if self.verbose_retrieval:
            print(f"   📍 Phase {current_phase} ({phase_info['label']})  "
                  f"Q{q_num + 1}/{self.max_questions}")

        # ── Within-phase sub-topic rotation ───────────────────────────────
        p1_end, p2_end = self._PHASE_BOUNDARIES.get(
            self.max_questions,
            (max(2, round(self.max_questions*0.30)),
             max(7, round(self.max_questions*0.75))))
        if current_phase == 1:   phase_start_idx = 0
        elif current_phase == 2: phase_start_idx = p1_end
        else:                    phase_start_idx = p2_end
        phase_qs_topics = [r.topic for r in self.session.session_data.questions[phase_start_idx:]]

        recent_cluster = self.SUBTOPIC_CLUSTERS.get(answered_topic, answered_topic)
        consecutive_same = 0
        for t in reversed(phase_qs_topics):
            if self.SUBTOPIC_CLUSTERS.get(t, t) == recent_cluster:
                consecutive_same += 1
            else:
                break

        # Phase boundary steering
        if answered_topic in preferred or answered_topic in allowed:
            resolved_topic = answered_topic
        else:
            resolved_topic = random.choice(preferred)
            if self.verbose_retrieval:
                print(f"   🔀 Steered: '{answered_topic}' → '{resolved_topic}' "
                      f"(phase {current_phase} boundary)")

        # Within-phase rotation override
        if consecutive_same >= self.MAX_SUBTOPIC_REPEAT and current_phase in (2, 3):
            CLUSTER_TO_TOPIC = {
                "OOP": "Python Ecosystem", "DSA": "DSA",
                "NumPy": "NumPy", "Pandas": "Pandas",
                "Flask": "Flask / FastAPI",
                "ML": "Machine Learning", "DS": "Data Science",
                "DL": "Deep Learning",
            }
            phase2_rotation = ["DSA", "NumPy", "Pandas", "Flask", "OOP"]
            phase3_rotation = ["ML", "DS", "DL"]
            rotation = phase2_rotation if current_phase == 2 else phase3_rotation
            used_clusters = {self.SUBTOPIC_CLUSTERS.get(t, t) for t in phase_qs_topics}
            for next_cluster in rotation:
                if next_cluster != recent_cluster:
                    next_topic = CLUSTER_TO_TOPIC.get(next_cluster, resolved_topic)
                    if self.verbose_retrieval:
                        print(f"   🔁 Sub-topic rotation: '{recent_cluster}' "
                              f"({consecutive_same}x) → '{next_cluster}'")
                    resolved_topic = next_topic
                    break

        # Build query
        query_text = f"{resolved_topic} {answered_record.question_text} {answered_record.user_answer}"
        query_emb = self.embedder.encode(query_text)

        self._context.current_topic = resolved_topic
        stage = self.cat.get_stage(len(self.session.session_data.questions), max_questions=self.max_questions)

        # Phase position
        q_answered = len(self.session.session_data.questions)
        if q_answered < p1_end:
            ph_len, ph_pos = p1_end, q_answered
        elif q_answered < p2_end:
            ph_len, ph_pos = p2_end - p1_end, q_answered - p1_end
        else:
            ph_len, ph_pos = self.max_questions - p2_end, q_answered - p2_end

        try:
            candidate, top_k = self.retrieval_engine.retrieve(
                query_embedding=query_emb,
                context=self._context,
                target_difficulty=target_difficulty,
                stage=stage,
                top_k=5,
                temperature=0.7,
                phase_position=ph_pos,
                phase_length=max(ph_len, 1),
                phase_number=current_phase,
                is_probe_phase=False
            )

            # Text-level duplicate guard
            def _norm(c):
                return self.retrieval_engine._normalize_text(c.question.question)
            filtered_top_k = [c for c in top_k if _norm(c) not in self._asked_texts]
            if filtered_top_k:
                candidate = filtered_top_k[0]
            else:
                candidate = self._fallback_candidate(self._context)

            if self.verbose_retrieval:
                self._print_retrieval_table(top_k, filtered_top_k, candidate)

        except Exception as e:
            print(f"⚠️  Retrieval failed: {e}. Falling back to random question.")
            candidate = self._fallback_candidate(self._context)

        # ── T5 paraphrase with full gate ──────────────────────────────────
        display_question = candidate.question.question
        t5_used = False
        if self.paraphraser is not None:
            try:
                t5_output = self.paraphraser.paraphrase(
                    topic=answered_topic,
                    prev_question=answered_record.question_text,
                    user_answer=answered_record.user_answer,
                    ref_question=candidate.question.question,
                    ref_answer=candidate.question.answer,
                    level=candidate.question.level
                )

                t5_lower = t5_output.strip().lower()
                ref_lower = candidate.question.question.strip().lower()
                too_short    = len(t5_output.split()) < 4
                not_question = not t5_output.strip().endswith("?")
                exact_copy   = t5_lower == ref_lower

                # Keyword preservation: >=50% of 4+-letter words must survive
                ref_content = set(re.findall(r"[a-z]{4,}", ref_lower))
                t5_content  = set(re.findall(r"[a-z]{4,}", t5_lower))
                kw_retained = len(ref_content & t5_content) / max(len(ref_content), 1)
                dropped_kws = kw_retained < 0.50

                # Cosine similarity gate: T5 output must stay close to the
                # original question embedding (threshold 0.72).
                sem_sim_low = False
                cos_sim = 1.0
                try:
                    q_emb_stored = np.array(candidate.question.embedding)
                    if len(q_emb_stored) > 0:
                        t5_emb  = self.embedder.encode(t5_output)
                        norm_q  = np.linalg.norm(q_emb_stored)
                        norm_t5 = np.linalg.norm(t5_emb)
                        if norm_q > 0 and norm_t5 > 0:
                            cos_sim = float(np.dot(q_emb_stored, t5_emb) / (norm_q * norm_t5))
                            sem_sim_low = cos_sim < 0.72
                except Exception:
                    pass

                rejected = too_short or not_question or exact_copy or dropped_kws or sem_sim_low

                if self.verbose_t5:
                    self._print_t5_debug(self.paraphraser.last_prompt,
                                         candidate.question.question, t5_output)
                    if rejected:
                        reason = ("too short"       if too_short    else
                                  "no ? ending"     if not_question else
                                  "exact copy"      if exact_copy   else
                                  f"dropped keywords ({kw_retained:.0%} retained)" if dropped_kws else
                                  f"semantic drift (cos_sim={cos_sim:.3f} < 0.72)")
                        print(f"⚠️  T5 gate rejected ({reason}) "
                              f"— using FAISS reference question.")

                if not rejected:
                    display_question = t5_output
                    t5_used = True

            except Exception as e:
                print(f"⚠️  T5 paraphrase failed: {e}")

        self._pending_question = candidate.question
        self._pending_display  = display_question
        self._pending_source   = "faiss_retrieval"
        self._pending_n_cands  = len(top_k) if "top_k" in dir() else 1
        self._pending_gen_ms   = 0.0
        self._pending_t5       = t5_used

        self._update_context_asked(candidate.question)
        self._asked_texts.add(self.retrieval_engine._normalize_text(candidate.question.question))
        self._global_usage[candidate.question.id] = self._global_usage.get(candidate.question.id, 0) + 1

        return display_question

    def _get_starter_question(self, topic: str, difficulty: str) -> Question:
        dataset = self.retrieval_engine.dataset
        topic_qs = [q for q in dataset if q.topic == topic]
        anchors = self._ANCHOR_SUBTOPICS.get(topic, [])
        anchor_qs = [q for q in dataset if q.topic in anchors]
        
        candidates = [q for q in anchor_qs if q.is_starter and q.level == difficulty]
        if candidates:
            return random.choice(candidates)
        candidates = [q for q in anchor_qs if q.is_starter]
        if candidates:
            return random.choice(candidates)
        candidates = [q for q in topic_qs if q.is_starter and q.level == difficulty]
        if candidates:
            return random.choice(candidates)
        candidates = [q for q in topic_qs if q.is_starter]
        if candidates:
            return random.choice(candidates)
        if topic_qs:
            return random.choice(topic_qs)
        candidates = [q for q in dataset if q.is_starter]
        if candidates:
            return random.choice(candidates)
        return random.choice(dataset)

    def _fallback_candidate(self, context: ConversationContext) -> RetrievalCandidate:
        def _norm(q):
            return self.retrieval_engine._normalize_text(q.question)
        unseen = [q for q in self.retrieval_engine.dataset if q.id not in context.asked_questions and _norm(q) not in self._asked_texts]
        if not unseen:
            unseen = [q for q in self.retrieval_engine.dataset if _norm(q) not in self._asked_texts]
        if not unseen:
            unseen = self.retrieval_engine.dataset
        q = random.choice(unseen)
        return RetrievalCandidate(question=q, distance=0.0, source_index='fallback')

    def _update_context_asked(self, question: Question):
        ctx = self._context
        ctx.asked_questions.add(question.id)
        ctx.recent_questions = (ctx.recent_questions + [question])[-5:]
        ctx.question_usage_frequency[question.id] = ctx.question_usage_frequency.get(question.id, 0) + 1

    def _build_feedback(self, score: float, matched_kw: List[str], all_kw: List[str]) -> str:
        if score >= 0.75:
            fb = "Excellent answer!"
        elif score >= 0.50:
            fb = "Good answer, could be more detailed."
        elif score >= 0.30:
            fb = "Partial answer — try to cover more key concepts."
        else:
            fb = "Answer needs improvement — review this topic."
        missing = [kw for kw in all_kw if kw not in matched_kw]
        if missing:
            fb += f" Consider mentioning: {', '.join(missing[:3])}."
        return fb

    def _save_reports(self):
        if self.session is None:
            return
        sid = self.session.session_data.session_id
        base = Path(self.reports_dir) / sid
        self.session.save_json(str(base) + '.json')
        self.session.save_csv(str(base) + '.csv')
        self.session.save_pdf(str(base) + '.pdf')
        print(f"\n📁 Reports saved in '{self.reports_dir}/' folder.")

    def _get_phase(self, question_number: int) -> int:
        n = self.max_questions
        if n in self._PHASE_BOUNDARIES:
            p1_end, p2_end = self._PHASE_BOUNDARIES[n]
        else:
            p1_end = max(2, round(n * 0.30))
            p2_end = max(p1_end + 3, round(n * 0.75))
        if question_number <= p1_end:
            return 1
        if question_number <= p2_end:
            return 2
        return 3

    def _print_retrieval_table(self, top_k, filtered, selected):
        """Print a formatted table of all retrieved candidates for inspection."""
        filtered_texts = {
            self.retrieval_engine._normalize_text(c.question.question)
            for c in filtered
        }
        sep = "─" * 110
        print("\n" + "="*110)
        print("🔬 RETRIEVAL DEBUG — FULL CANDIDATE TABLE")
        print(f"{'='*110}")
        print(f"  {'#':<3}  {'Q-ID':<6}  {'Topic':<22}  {'Lvl':<13}  "
              f"{'Ret':>5}  {'Div':>5}  {'Final':>5}  "
              f"{'Src':<10}  {'Status':<10}  Question (first 55 chars)")
        print(sep)
        for i, c in enumerate(top_k, 1):
            norm    = self.retrieval_engine._normalize_text(c.question.question)
            blocked = "BLOCKED" if norm in self._asked_texts else (
                "✅KEPT" if norm in filtered_texts else "FILTERED")
            chosen  = " ◀ CHOSEN" if c.question.id == selected.question.id else ""
            print(f"  {i:<3}  {c.question.id:<6}  {c.question.topic:<22}  "
                  f"{c.question.level:<13}  "
                  f"{c.retrieval_score:>5.3f}  {c.diversity_score:>5.3f}  "
                  f"{c.final_score:>5.3f}  "
                  f"{c.source_index:<10}  {blocked:<10}  "
                  f"{c.question.question[:55]}{chosen}")
        print(sep)
        blocked_count = sum(
            1 for c in top_k
            if self.retrieval_engine._normalize_text(c.question.question) in self._asked_texts
        )
        print(f"  Blocked by asked_texts: {blocked_count} / {len(top_k)}   "
              f"Selected: Q{selected.question.id} — {selected.question.question[:60]}")
        print("="*110 + "\n")

    def _print_t5_debug(self, prompt: str, ref_question: str, generated: str):
        """Print the exact T5 prompt and output for inspection."""
        print("\n" + "="*80)
        print("🤖 T5 DEBUG  (v5 — paraphrase task)")
        print("="*80)
        print("── PROMPT ─" + "─"*70)
        print(prompt)
        print("── FAISS REF (original question passed to T5) ─" + "─"*38)
        print(f"  {ref_question}")
        print("── T5 OUTPUT (paraphrase) ─" + "─"*55)
        print(f"  {generated}")
        print("="*80 + "\n")

    def get_session_summary(self) -> Optional[Dict]:
        if self.session is None:
            return None
        stats = self.session.session_data.statistics
        return {
            "session_id": self.session.session_data.session_id,
            "total_questions": stats.total_questions,
            "avg_quality": stats.avg_answer_quality,
            "duration_minutes": self.session.session_data.duration_minutes,
            "topic_coverage": stats.topic_coverage,
            "difficulty_dist": stats.difficulty_distribution,
            "strong_areas": stats.strong_areas,
            "weak_areas": stats.weak_areas,
            "performance_trend": stats.performance_trend
        }


# ============================================================================
# TERMINAL INTERFACE
# ============================================================================

def run_terminal_interview(topic: str = "Core Python", starting_difficulty: str = "Basic",
                           max_questions: int = 10, use_t5: bool = True,
                           t5_model_path: str = 'models/best_model',
                           verbose_retrieval: bool = True, verbose_t5: bool = True):
    
    print("\n" + "="*60)
    print("🎤 INTERVIEW SIMULATION PLATFORM")
    print("="*60)
    print(f"Topic:       {topic}")
    print(f"Difficulty:  {starting_difficulty} (adaptive)")
    print(f"Questions:   {max_questions}")
    print("="*60)
    print("Type your answers and press ENTER.")
    print("Type 'skip' / 'don\'t know' / 'idk' to skip a question.")
    print("Type 'quit' at any time to exit early.\n")

    engine = InterviewEngine(
        max_questions=max_questions,
        use_t5=use_t5,
        t5_model_path=t5_model_path,
        verbose_retrieval=verbose_retrieval,
        verbose_t5=verbose_t5
    )

    question = engine.start_interview(topic, starting_difficulty)
    q_num = 1
    
    while True:
        print(f"\n{'─'*60}")
        print(f"Q{q_num}: {question}")
        print(f"{'─'*60}")
        user_answer = input("Your answer: ").strip()
        
        if user_answer.lower() in ('quit', 'exit', 'q'):
            print("\n⚠️  Interview ended early by user.")
            if engine.session:
                engine.session.close()
                engine._save_reports()
            break
        
        result = engine.submit_answer(user_answer)
        
        if result.get('skipped'):
            print(f"\n  ⏭  Skipped.  |  {result['feedback']}")
        else:
            score_pct = int(result['quality_score'] * 100)
            bar_filled = int(score_pct / 10)
            bar = "█" * bar_filled + "░" * (10 - bar_filled)
            print(f"\n  ✔ Score: {score_pct}% [{bar}]  |  {result['feedback']}")
        
        if result['is_complete']:
            print("\n" + "="*60)
            print("🏁 INTERVIEW COMPLETE!")
            print("="*60)
            summary = engine.get_session_summary()
            if summary:
                print(f"\n📊 RESULTS SUMMARY")
                print(f"   Total Questions : {summary['total_questions']}")
                print(f"   Average Score   : {int(summary['avg_quality']*100)}%")
                print(f"   Duration        : {summary['duration_minutes']:.1f} min")
                print(f"\n   Topics Covered  : {summary['topic_coverage']}")
                if summary['strong_areas']:
                    print(f"   Strong Areas    : {', '.join(summary['strong_areas'])}")
                if summary['weak_areas']:
                    print(f"   Weak Areas      : {', '.join(summary['weak_areas'])}")
            print(f"\n📁 Reports saved in 'reports/' folder.")
            break
        
        question = result['next_question']
        q_num += 1


if __name__ == "__main__":
    run_terminal_interview(
        topic="Core Python",
        starting_difficulty="Basic",
        max_questions=10,
        use_t5=True,
        t5_model_path='models/best_model',
        verbose_retrieval=True,
        verbose_t5=True
    )