import json
import random
from collections import defaultdict

class QuestionService:
    """Handles loading and managing interview questions"""
    
    def __init__(self):
        self.all_questions = []
        self.questions_by_topic = defaultdict(list)
        self.topics = []
        
    def load_questions(self, training_files):
        """Load questions from training data files"""
        print("📖 Loading questions from dataset...")
        
        for file_path in training_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict):
                            question = item.get('target', '').strip()
                            context = item.get('input', '').strip()
                            metadata = item.get('metadata', {})
                            topic = metadata.get('input_topic', 'General')
                            
                            if question and len(question) > 5:
                                question_id = len(self.all_questions) + 1
                                
                                self.all_questions.append({
                                    'id': question_id,
                                    'text': question,
                                    'topic': topic,
                                    'context': context
                                })
                                
                                self.questions_by_topic[topic].append({
                                    'id': question_id,
                                    'text': question,
                                    'context': context
                                })
                
                print(f"  ✅ Loaded from {file_path}")
                
            except Exception as e:
                print(f"  ❌ Error loading {file_path}: {e}")
        
        self.topics = sorted(list(self.questions_by_topic.keys()))
        print(f"✅ Total questions: {len(self.all_questions)}")
        print(f"✅ Topics: {self.topics}")
        
        return self.all_questions, self.questions_by_topic
    
    def get_questions_for_session(self, topic, num_questions):
        """Get random questions for a session"""
        if topic == 'General':
            # Combine all questions
            all_questions = []
            for t, questions in self.questions_by_topic.items():
                all_questions.extend(questions)
            
            if not all_questions:
                return []
            
            num = min(num_questions, len(all_questions))
            return random.sample(all_questions, num)
        else:
            # Get questions for specific topic
            topic_questions = self.questions_by_topic.get(topic, [])
            if not topic_questions:
                return []
            
            num = min(num_questions, len(topic_questions))
            if len(topic_questions) < num_questions:
                # Duplicate if not enough questions
                while len(topic_questions) < num_questions:
                    topic_questions.extend(topic_questions[:min(len(topic_questions), num_questions - len(topic_questions))])
            
            return random.sample(topic_questions, num)