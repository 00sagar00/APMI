"""
Retrieval Engine - Multi-Index FAISS Search with Scoring & Filtering
With Answer Embedding Support for Knowledge Gap Detection
"""

import numpy as np
import faiss
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from collections import Counter
import re


# ============================================================================
# SHARED TOPIC-NAME SANITISER
# ============================================================================

def sanitise_topic_name(topic: str) -> str:
    name = topic.replace("&", "and").replace("/", "_")
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
    return name.strip("_")

def topic_index_name(topic: str) -> str:
    return f"topic_{sanitise_topic_name(topic)}"


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Question:
    """Question object from dataset with both question and answer embeddings"""
    id: int
    topic: str
    question: str
    answer: str
    level: str
    keywords: List[str]
    question_type: str
    is_starter: bool
    is_cross_topic: bool
    embedding: np.ndarray           # question embedding (topic + question + answer)
    answer_embedding: np.ndarray    # separate answer embedding
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            id=data['id'],
            topic=data['topic'],
            question=data['question'],
            answer=data['answer'],
            level=data.get('level', 'Intermediate'),
            keywords=data.get('keywords', []),
            question_type=data.get('question_type', 'general'),
            is_starter=data.get('is_starter', False),
            is_cross_topic=data.get('is_cross_topic', False),
            embedding=np.array(data.get('embedding', [])),
            answer_embedding=np.array(data.get('answer_embedding', []))
        )


@dataclass
class RetrievalCandidate:
    """Candidate question with scores"""
    question: Question
    distance: float
    retrieval_score: float = 0.0
    diversity_score: float = 0.0
    final_score: float = 0.0
    source_index: str = ""
    semantic_score: float = 0.0
    topic_score: float = 0.0
    difficulty_score: float = 0.0
    cross_topic_score: float = 0.0
    lexical_diversity: float = 0.0
    structural_diversity: float = 0.0
    embedding_diversity: float = 0.0
    freshness_score: float = 0.0
    knowledge_gap_score: float = 0.0  # NEW: how well candidate fills knowledge gap


@dataclass
class ConversationContext:
    """Current conversation state"""
    current_topic: str
    current_question: str
    user_answer: str
    question_count: int
    asked_questions: Set[int]
    topic_sequence: List[str]
    difficulty_trajectory: List[str]
    recent_questions: List[Question]
    question_usage_frequency: Dict[int, int]


# ============================================================================
# MAIN RETRIEVAL ENGINE
# ============================================================================

class RetrievalEngine:
    """
    Multi-Index FAISS Retrieval with Intelligent Scoring
    Now with Answer Embedding Support for Knowledge Gap Detection
    """
    
    LEVELS = ['Basic', 'Intermediate', 'Advanced']
    
    # Topic categories for related scoring
    TOPIC_CATEGORIES = {
        "Core Python": ["Core Python", "Python"],
        "Python Ecosystem": ["Python Ecosystem", "OOP", "DSA", "NumPy", "Pandas", "Flask / FastAPI", "JSON", "gTTS (Google Text-to-Speech)"],
        "Data Science": ["Data Science", "Statistics", "Data Mining", "Feature Engineering", "A/B Testing"],
        "Machine Learning": ["Machine Learning", "ML Theory", "AI", "Reinforcement Learning", "Recommendation Systems"],
        "Deep Learning & NLP": ["Deep Learning & NLP", "Deep Learning", "Natural Language Processing", "NLP", "Computer Vision"],
        "Databases & Systems": ["Databases & Systems", "DBMS", "SQL", "OS", "System Design"],
    }
    
    CATEGORY_ROTATION = ["Core Python", "Python Ecosystem", "Data Science", "Machine Learning", "Deep Learning & NLP", "Databases & Systems"]
    
    def __init__(self, indices_dir: str = 'indices', dataset_file: str = 'training_data/dataset_processed.json',
                 embedding_model=None):
        self.indices_dir = Path(indices_dir)
        self.dataset_file = dataset_file
        self.embedding_model = embedding_model
        self._load_dataset()
        self._load_indices()
        self._build_topic_maps()
        print(f"✅ Retrieval Engine initialized")
        print(f"   Dataset: {len(self.dataset)} questions")
        print(f"   Indices: {len(self.indices)} loaded")
    
    def _normalize_text(self, text: str) -> str:
        """Normalize question text for comparison"""
        text = text.lower().strip()
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text
    
    def _load_dataset(self):
        """Load processed dataset with answer embeddings"""
        print(f"📂 Loading dataset from {self.dataset_file}...")
        with open(self.dataset_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        seen_texts: Dict[str, int] = {}
        unique_data = []
        duplicate_count = 0
        
        for item in data:
            norm = self._normalize_text(item['question'])
            if norm not in seen_texts:
                seen_texts[norm] = item['id']
                unique_data.append(item)
            else:
                duplicate_count += 1
        
        if duplicate_count:
            print(f"⚠️  Removed {duplicate_count} duplicate question(s) at load time")
        
        self.dataset = [Question.from_dict(item) for item in unique_data]
        self._dataset_list = self.dataset
        self.question_by_id = {q.id: q for q in self.dataset}
        self.canonical_by_text: Dict[str, Question] = {
            self._normalize_text(q.question): q for q in self.dataset
        }
        print(f"✅ Loaded {len(self.dataset)} unique questions")
    
    def _load_indices(self):
        """Load all FAISS indices"""
        print(f"📂 Loading FAISS indices from {self.indices_dir}...")
        metadata_file = self.indices_dir / 'metadata.pkl'
        with open(metadata_file, 'rb') as f:
            self.metadata = pickle.load(f)
        
        self.indices = {}
        for name in self.metadata.keys():
            index_file = self.indices_dir / f'{name}.index'
            self.indices[name] = faiss.read_index(str(index_file))
        
        print(f"✅ Loaded {len(self.indices)} indices:")
        for name, meta in self.metadata.items():
            print(f"   - {name}: {meta['total_vectors']} vectors")
    
    def _build_topic_maps(self):
        """Build reverse topic mapping"""
        self._topic_to_cat: Dict[str, str] = {}
        for cat, members in self.TOPIC_CATEGORIES.items():
            for t in members:
                self._topic_to_cat[t] = cat
    
    def _get_topic_category(self, topic: str) -> str:
        return self._topic_to_cat.get(topic, "Unknown")
    
    def _get_same_category_topics(self, topic: str) -> List[str]:
        cat = self._topic_to_cat.get(topic)
        if not cat:
            return []
        return [t for t in self.TOPIC_CATEGORIES.get(cat, []) if t != topic]
    
    # ========================================================================
    # STEP 1: MULTI-INDEX RETRIEVAL
    # ========================================================================
    
    def retrieve_candidates(self, query_embedding: np.ndarray, context: ConversationContext,
                            target_difficulty: str = "Intermediate") -> List[RetrievalCandidate]:
        """Retrieve candidates from all indices"""
        all_candidates = []
        
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype('float32')
        
        semantic_candidates = self._search_index('semantic', query_embedding, k=15, source='semantic')
        all_candidates.extend(semantic_candidates)
        
        topic_idx_name = topic_index_name(context.current_topic)
        if topic_idx_name in self.indices:
            topic_candidates = self._search_index(topic_idx_name, query_embedding, k=10, source='topic')
            all_candidates.extend(topic_candidates)
        
        difficulty_index_name = f'difficulty_{target_difficulty}'
        if difficulty_index_name in self.indices:
            difficulty_candidates = self._search_index(difficulty_index_name, query_embedding, k=12, source='difficulty')
            all_candidates.extend(difficulty_candidates)
        
        if 'cross_topic' in self.indices:
            cross_candidates = self._search_index('cross_topic', query_embedding, k=5, source='cross_topic')
            all_candidates.extend(cross_candidates)
        
        unique_candidates = self._deduplicate_candidates(all_candidates)
        print(f"📊 Retrieved: {len(all_candidates)} total, {len(unique_candidates)} unique")
        return unique_candidates
    
    def _search_index(self, index_name: str, query_embedding: np.ndarray, k: int, source: str) -> List[RetrievalCandidate]:
        """Search a single FAISS index"""
        index = self.indices[index_name]
        meta = self.metadata[index_name]
        distances, indices = index.search(query_embedding, k)
        candidates = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(meta['question_ids']):
                q_id = meta['question_ids'][idx]
                if q_id in self.question_by_id:
                    question = self.question_by_id[q_id]
                    candidates.append(RetrievalCandidate(
                        question=question,
                        distance=float(dist),
                        source_index=source
                    ))
        return candidates
    
    def _deduplicate_candidates(self, candidates: List[RetrievalCandidate]) -> List[RetrievalCandidate]:
        """Remove duplicate candidates by ID and normalized text"""
        by_id: Dict[int, RetrievalCandidate] = {}
        for candidate in candidates:
            q_id = candidate.question.id
            if q_id not in by_id or candidate.distance < by_id[q_id].distance:
                by_id[q_id] = candidate
        
        by_text: Dict[str, RetrievalCandidate] = {}
        for candidate in by_id.values():
            norm = self._normalize_text(candidate.question.question)
            if norm not in by_text or candidate.distance < by_text[norm].distance:
                by_text[norm] = candidate
        
        return list(by_text.values())
    
    # ========================================================================
    # STEP 2: SCORING & FUSION
    # ========================================================================
    
    def score_candidates(self, candidates: List[RetrievalCandidate], query_embedding: np.ndarray,
                         context: ConversationContext, target_difficulty: str = "Intermediate",
                         stage: str = "mid") -> List[RetrievalCandidate]:
        """Score all candidates with weighted fusion"""
        weights = self._get_stage_weights(stage)
        
        for candidate in candidates:
            candidate.semantic_score = self._calculate_semantic_score(candidate, query_embedding)
            candidate.topic_score = self._calculate_topic_score(candidate, context)
            candidate.difficulty_score = self._calculate_difficulty_score(candidate, target_difficulty)
            candidate.cross_topic_score = 0.2 if candidate.source_index == 'cross_topic' else 0.0
            
            candidate.retrieval_score = (
                weights['alpha'] * candidate.semantic_score +
                weights['beta'] * candidate.topic_score +
                weights['gamma'] * candidate.difficulty_score +
                weights['delta'] * candidate.cross_topic_score
            )
        
        candidates.sort(key=lambda c: c.retrieval_score, reverse=True)
        return candidates
    
    def _get_stage_weights(self, stage: str) -> Dict[str, float]:
        weights = {
            'early': {'alpha': 0.40, 'beta': 0.40, 'gamma': 0.20, 'delta': 0.00},
            'mid':   {'alpha': 0.35, 'beta': 0.30, 'gamma': 0.25, 'delta': 0.10},
            'late':  {'alpha': 0.30, 'beta': 0.25, 'gamma': 0.25, 'delta': 0.20}
        }
        return weights.get(stage, weights['mid'])
    
    def _calculate_semantic_score(self, candidate: RetrievalCandidate, query_embedding: np.ndarray) -> float:
        max_distance = 2.0
        similarity = 1 - (candidate.distance / max_distance)
        return max(0.0, min(1.0, similarity))
    
    def _calculate_topic_score(self, candidate: RetrievalCandidate, context: ConversationContext) -> float:
        candidate_topic = candidate.question.topic
        current_topic = context.current_topic
        
        if candidate_topic == current_topic:
            return 1.0
        
        same_cat = self._get_same_category_topics(current_topic)
        if candidate_topic in same_cat:
            return 1.0
        
        current_cat = self._get_topic_category(current_topic)
        candidate_cat = self._get_topic_category(candidate_topic)
        
        adjacent = {
            ("Core Python", "Python Ecosystem"),
            ("Python Ecosystem", "Core Python"),
            ("Python Ecosystem", "Data Science"),
            ("Data Science", "Python Ecosystem"),
            ("Machine Learning", "Data Science"),
            ("Data Science", "Machine Learning"),
            ("Machine Learning", "Deep Learning & NLP"),
            ("Deep Learning & NLP", "Machine Learning"),
        }
        
        if (current_cat, candidate_cat) in adjacent:
            return 0.4
        
        return 0.15
    
    def _calculate_difficulty_score(self, candidate: RetrievalCandidate, target_difficulty: str) -> float:
        target_idx = self.LEVELS.index(target_difficulty)
        candidate_idx = self.LEVELS.index(candidate.question.level)
        distance = abs(target_idx - candidate_idx)
        return np.exp(-distance)
    
    # ========================================================================
    # STEP 3: CONSTRAINT FILTERING
    # ========================================================================
    
    def apply_constraints(self, candidates: List[RetrievalCandidate], context: ConversationContext,
                          threshold: float = 0.75) -> List[RetrievalCandidate]:
        """Apply hard constraint filters"""
        filtered = [c for c in candidates if c.question.id not in context.asked_questions]
        filtered = self._filter_semantic_repetition(filtered, context, threshold)
        filtered = self._filter_topic_switching(filtered, context)
        filtered = self._filter_edit_distance(filtered, context)
        print(f"🔍 Filtered: {len(candidates)} → {len(filtered)} candidates")
        return filtered
    
    def _filter_semantic_repetition(self, candidates: List[RetrievalCandidate], context: ConversationContext,
                                     threshold: float = 0.75) -> List[RetrievalCandidate]:
        if not context.asked_questions:
            return candidates
        
        asked_embeddings = [
            q.embedding for q in self._dataset_list
            if q.id in context.asked_questions and len(q.embedding) > 0
        ]
        
        if not asked_embeddings:
            return candidates
        
        filtered = []
        for candidate in candidates:
            sims = [self._cosine_similarity(candidate.question.embedding, emb) for emb in asked_embeddings]
            if max(sims) < threshold:
                filtered.append(candidate)
        
        return filtered if filtered else candidates
    
    def _filter_topic_switching(self, candidates: List[RetrievalCandidate], context: ConversationContext,
                                 max_consecutive: int = 3) -> List[RetrievalCandidate]:
        if len(context.topic_sequence) < max_consecutive:
            return candidates
        
        last_n = context.topic_sequence[-max_consecutive:]
        last_n_cats = [self._get_topic_category(t) for t in last_n]
        current_cat = self._get_topic_category(context.current_topic)
        
        if len(set(last_n_cats)) > 1 or last_n_cats[0] != current_cat:
            return candidates
        
        rotation = self.CATEGORY_ROTATION
        if current_cat in rotation:
            curr_idx = rotation.index(current_cat)
            for offset in range(1, len(rotation)):
                next_cat = rotation[(curr_idx + offset) % len(rotation)]
                next_candidates = [c for c in candidates if self._get_topic_category(c.question.topic) == next_cat]
                if next_candidates:
                    return next_candidates
        
        other = [c for c in candidates if self._get_topic_category(c.question.topic) != current_cat]
        return other if other else candidates
    
    def _filter_edit_distance(self, candidates: List[RetrievalCandidate], context: ConversationContext,
                               min_distance: float = 0.3) -> List[RetrievalCandidate]:
        if not context.recent_questions:
            return candidates
        
        recent_texts = [q.question for q in context.recent_questions[-10:]]
        
        filtered = []
        for candidate in candidates:
            min_dist = 1.0
            for recent_text in recent_texts:
                dist = self._normalized_edit_distance(candidate.question.question, recent_text)
                min_dist = min(min_dist, dist)
            if min_dist >= min_distance:
                filtered.append(candidate)
        
        return filtered
    
    # ========================================================================
    # STEP 4: DIVERSITY SCORING
    # ========================================================================
    
    def calculate_diversity(self, candidates: List[RetrievalCandidate], context: ConversationContext) -> List[RetrievalCandidate]:
        """Calculate multi-dimensional diversity scores"""
        for candidate in candidates:
            candidate.lexical_diversity = self._calculate_lexical_diversity(candidate, context)
            candidate.structural_diversity = self._calculate_structural_diversity(candidate, context)
            candidate.embedding_diversity = self._calculate_embedding_diversity(candidate, context)
            candidate.freshness_score = self._calculate_freshness(candidate, context)
            
            candidate.diversity_score = (
                0.30 * candidate.lexical_diversity +
                0.25 * candidate.structural_diversity +
                0.30 * candidate.embedding_diversity +
                0.15 * candidate.freshness_score
            )
        
        return candidates
    
    def _calculate_lexical_diversity(self, candidate: RetrievalCandidate, context: ConversationContext) -> float:
        if not context.recent_questions:
            return 1.0
        
        candidate_words = set(self._tokenize(candidate.question.question))
        recent_words = set()
        for q in context.recent_questions:
            recent_words.update(self._tokenize(q.question))
        
        if not candidate_words:
            return 0.0
        
        overlap = len(candidate_words & recent_words)
        return 1 - (overlap / len(candidate_words))
    
    def _calculate_structural_diversity(self, candidate: RetrievalCandidate, context: ConversationContext) -> float:
        if not context.recent_questions:
            return 1.0
        
        recent_types = [q.question_type for q in context.recent_questions]
        type_count = recent_types.count(candidate.question.question_type)
        return 1 - (type_count / len(recent_types))
    
    def _calculate_embedding_diversity(self, candidate: RetrievalCandidate, context: ConversationContext) -> float:
        if not context.recent_questions:
            return 1.0
        
        max_similarity = 0.0
        for recent_q in context.recent_questions:
            sim = self._cosine_similarity(candidate.question.embedding, recent_q.embedding)
            max_similarity = max(max_similarity, sim)
        
        return 1 - max_similarity
    
    def _calculate_freshness(self, candidate: RetrievalCandidate, context: ConversationContext) -> float:
        usage_count = context.question_usage_frequency.get(candidate.question.id, 0)
        total_questions = len(self.dataset)
        freshness = 1 - (usage_count / np.sqrt(total_questions))
        return max(0.0, freshness)
    
    # ========================================================================
    # STEP 5: FINAL SCORING WITH KNOWLEDGE GAP
    # ========================================================================
    
    def final_scoring(self, candidates: List[RetrievalCandidate], stage: str = "mid",
                      target_difficulty: str = "Basic", phase_position: int = 0,
                      phase_length: int = 3, phase_number: int = 2,
                      user_answer_embedding: np.ndarray = None,
                      ideal_answer_embedding: np.ndarray = None,
                      is_probe_phase: bool = False) -> List[RetrievalCandidate]:
        """
        Combine retrieval and diversity scores with difficulty awareness.
        NEW: Add knowledge gap scoring during probe phase.
        """
        lambda_val = {'early': 0.7, 'mid': 0.6, 'late': 0.5}.get(stage, 0.6)
        
        # Compute knowledge gap if embeddings provided
        knowledge_gap = 0.0
        if user_answer_embedding is not None and ideal_answer_embedding is not None:
            knowledge_gap = self._cosine_similarity(user_answer_embedding, ideal_answer_embedding)
        
        for candidate in candidates:
            diversity_capped = min(candidate.diversity_score, 0.75)
            base = lambda_val * candidate.retrieval_score + (1 - lambda_val) * diversity_capped
            
            # Determine expected difficulty band
            if phase_number == 1:
                expected_band = 0
            elif phase_number == 3:
                phase_frac = phase_position / max(phase_length - 1, 1)
                expected_band = 1 if phase_frac < 0.60 else 2
            else:
                phase_frac = phase_position / max(phase_length - 1, 1)
                if phase_frac < 0.33:
                    expected_band = 0
                elif phase_frac < 0.66:
                    expected_band = 1
                else:
                    expected_band = 2
            
            cand_level = self.LEVELS.index(candidate.question.level if candidate.question.level in self.LEVELS else 'Basic')
            level_gap = cand_level - expected_band
            
            if level_gap == 1:
                diff_mult = 0.82
            elif level_gap >= 2:
                diff_mult = 0.65
            else:
                diff_mult = 1.0
            
            candidate.final_score = base * diff_mult
            
            # NEW: Add knowledge gap bonus during probe phase
            if is_probe_phase and knowledge_gap < 0.45 and len(candidate.question.answer_embedding) > 0:
                # For weak answers, we want questions whose answers are SIMILAR to ideal answer
                candidate_ans_sim = self._cosine_similarity(
                    candidate.question.answer_embedding,
                    ideal_answer_embedding
                )
                candidate.knowledge_gap_score = candidate_ans_sim
                candidate.final_score += 0.35 * candidate_ans_sim  # Bonus during probe
        
        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates
    
    # ========================================================================
    # STEP 6: SELECTION
    # ========================================================================
    
    def select_top_k(self, candidates: List[RetrievalCandidate], k: int = 5) -> List[RetrievalCandidate]:
        return candidates[:k]
    
    def stochastic_selection(self, candidates: List[RetrievalCandidate], temperature: float = 0.7) -> RetrievalCandidate:
        if not candidates:
            raise ValueError("No candidates to select from")
        if len(candidates) == 1:
            return candidates[0]
        
        scores = np.array([c.final_score for c in candidates])
        scaled = scores / temperature
        exp_scores = np.exp(scaled - np.max(scaled))
        probabilities = exp_scores / np.sum(exp_scores)
        selected_idx = np.random.choice(len(candidates), p=probabilities)
        return candidates[selected_idx]
    
    # ========================================================================
    # MAIN RETRIEVAL FUNCTION
    # ========================================================================
    
    def retrieve(self, query_embedding: np.ndarray, context: ConversationContext,
                 target_difficulty: str = "Intermediate", stage: str = "mid",
                 top_k: int = 5, temperature: float = 0.7,
                 phase_position: int = 0, phase_length: int = 3, phase_number: int = 2,
                 user_answer_embedding: np.ndarray = None,
                 ideal_answer_embedding: np.ndarray = None,
                 is_probe_phase: bool = False) -> Tuple[RetrievalCandidate, List[RetrievalCandidate]]:
        """Complete retrieval pipeline with knowledge gap support"""
        
        print("\n" + "="*70)
        print("🔍 RETRIEVAL PIPELINE")
        print("="*70)
        
        print("\n1️⃣ Multi-index retrieval...")
        candidates = self.retrieve_candidates(query_embedding, context, target_difficulty)
        
        print("\n2️⃣ Scoring candidates...")
        candidates = self.score_candidates(candidates, query_embedding, context, target_difficulty, stage)
        print(f"   Top-3 retrieval scores: {[f'{c.retrieval_score:.3f}' for c in candidates[:3]]}")
        
        print("\n3️⃣ Applying constraints...")
        candidates = self.apply_constraints(candidates, context)
        
        print("\n4️⃣ Calculating diversity...")
        candidates = self.calculate_diversity(candidates, context)
        print(f"   Top-3 diversity scores: {[f'{c.diversity_score:.3f}' for c in candidates[:3]]}")
        
        print("\n5️⃣ Final scoring...")
        candidates = self.final_scoring(
            candidates, stage, target_difficulty,
            phase_position, phase_length, phase_number,
            user_answer_embedding, ideal_answer_embedding, is_probe_phase
        )
        top_candidates = self.select_top_k(candidates, top_k)
        print(f"   Top-{top_k} final scores: {[f'{c.final_score:.3f}' for c in top_candidates]}")
        
        print("\n6️⃣ Stochastic selection...")
        selected = self.stochastic_selection(top_candidates, temperature)
        print(f"   Selected: Q{selected.question.id} (score: {selected.final_score:.3f})")
        
        print("\n" + "="*70 + "\n")
        return selected, top_candidates
    
    # ========================================================================
    # UTILITY FUNCTIONS
    # ========================================================================
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        if len(a) == 0 or len(b) == 0:
            return 0.0
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)
    
    def _normalized_edit_distance(self, s1: str, s2: str) -> float:
        m, n = len(s1), len(s2)
        if m == 0:
            return 0.0 if n == 0 else 1.0
        if n == 0:
            return 1.0
        
        d = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            d[i][0] = i
        for j in range(n + 1):
            d[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if s1[i-1] == s2[j-1] else 1
                d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + cost)
        
        max_len = max(m, n)
        return d[m][n] / max_len
    
    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        words = re.findall(r'\b[a-z]{3,}\b', text)
        stopwords = {'the', 'is', 'at', 'which', 'on', 'a', 'an', 'and',
                    'or', 'but', 'in', 'with', 'to', 'for', 'of', 'as', 'are'}
        return [w for w in words if w not in stopwords]


# ============================================================================
# DIAGNOSTIC ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import argparse
    from sentence_transformers import SentenceTransformer
    
    parser = argparse.ArgumentParser(description="Inspect RetrievalEngine output.")
    parser.add_argument("--dataset", default=r"training_data\dataset_processed.json")
    parser.add_argument("--indices", default="indices")
    parser.add_argument("--topic", default="Core Python")
    parser.add_argument("--difficulty", default="Basic", choices=["Basic", "Intermediate", "Advanced"])
    parser.add_argument("--stage", default="mid", choices=["early", "mid", "late"])
    parser.add_argument("--question", default="What is a list in Python?")
    parser.add_argument("--answer", default="A list is an ordered mutable collection")
    parser.add_argument("--top_k", default=5, type=int)
    args = parser.parse_args()
    
    print("\n" + "="*65)
    print("  Retrieval Engine — Diagnostic Run")
    print("="*65)
    print(f"  Topic      : {args.topic}")
    print(f"  Difficulty : {args.difficulty}")
    print(f"  Stage      : {args.stage}")
    print(f"  Query Q    : {args.question}")
    print(f"  Query A    : {args.answer}")
    print("="*65 + "\n")
    
    print("Loading embedding model ...")
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    
    engine = RetrievalEngine(indices_dir=args.indices, dataset_file=args.dataset, embedding_model=embedder)
    
    query_text = f"{args.topic} {args.question} {args.answer}"
    query_emb = embedder.encode(query_text)
    
    context = ConversationContext(
        current_topic=args.topic,
        current_question=args.question,
        user_answer=args.answer,
        question_count=5,
        asked_questions=set(),
        topic_sequence=[args.topic] * 3,
        difficulty_trajectory=[args.difficulty] * 3,
        recent_questions=engine.dataset[:3],
        question_usage_frequency={},
    )
    
    selected, top_k = engine.retrieve(
        query_embedding=query_emb,
        context=context,
        target_difficulty=args.difficulty,
        stage=args.stage,
        top_k=args.top_k,
        temperature=0.7,
    )
    
    W = 65
    print("\n" + "="*W)
    print("  SELECTED QUESTION")
    print("="*W)
    print(f"  Q{selected.question.id} [{selected.question.topic} — {selected.question.level}]")
    print(f"  {selected.question.question}")
    print(f"\n  Scores → final={selected.final_score:.3f}  "
          f"retrieval={selected.retrieval_score:.3f}  "
          f"diversity={selected.diversity_score:.3f}")
    
    print(f"\n{'─'*W}")
    print(f"  ALL TOP-{len(top_k)} CANDIDATES")
    print(f"{'─'*W}")
    print(f"  {'#':<3}  {'Q-ID':<6}  {'Topic':<28}  {'Lvl':<13}  "
          f"{'Ret':>5}  {'Div':>5}  {'Final':>5}")
    print(f"  {'─'*60}")
    for i, c in enumerate(top_k, 1):
        chosen = " ◀" if c.question.id == selected.question.id else ""
        print(f"  {i:<3}  {c.question.id:<6}  {c.question.topic:<28}  "
              f"{c.question.level:<13}  "
              f"{c.retrieval_score:>5.3f}  {c.diversity_score:>5.3f}  "
              f"{c.final_score:>5.3f}{chosen}")
    print("="*W + "\n")