import pickle
import json

# Load metadata
with open('models/semantic_index/metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)

print("="*50)
print("METADATA STRUCTURE")
print("="*50)
print(f"Keys in metadata: {list(metadata.keys())}")
print()

# Inspect each topic
for key in metadata.keys():
    if key.startswith('topic_'):
        print(f"\n{key}:")
        data = metadata[key]
        print(f"  - Type: {data.get('type', 'N/A')}")
        print(f"  - Topic: {data.get('topic', 'N/A')}")
        print(f"  - Dimension: {data.get('dimension', 'N/A')}")
        print(f"  - Total vectors: {data.get('total_vectors', 'N/A')}")
        
        # Show first 5 question IDs
        question_ids = data.get('question_ids', [])
        print(f"  - Question IDs (first 5): {question_ids[:5]}")
        print(f"  - Total questions: {len(question_ids)}")

# Check if there's a mapping from IDs to actual questions
print("\n" + "="*50)
print("Looking for question texts...")
print("="*50)

# Try to find actual question texts
if 'semantic' in metadata:
    semantic_data = metadata['semantic']
    question_ids = semantic_data.get('question_ids', [])
    print(f"Semantic has {len(question_ids)} question IDs")
    print(f"First 10 question IDs: {question_ids[:10]}")