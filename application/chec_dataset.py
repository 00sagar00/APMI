import json
import os

print("="*60)
print("Checking Dataset Structure")
print("="*60)

# Load train.json
if os.path.exists('training_data/train.json'):
    with open('training_data/train.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"\nTotal items in train.json: {len(data)}")
    
    # Show first 3 items structure
    print("\nFirst 3 items structure:")
    for i, item in enumerate(data[:3]):
        print(f"\nItem {i+1}:")
        print(f"  Keys: {list(item.keys())}")
        print(f"  Target (Question): {item.get('target', '')[:100]}...")
        print(f"  Input (Context/Answer): {item.get('input', '')[:100]}...")
        print(f"  Metadata: {item.get('metadata', {})}")

# Count questions by topic
topic_counts = {}
for item in data:
    metadata = item.get('metadata', {})
    topic = metadata.get('topic', 'Unknown')
    topic_counts[topic] = topic_counts.get(topic, 0) + 1

print("\n" + "="*60)
print("Questions by Topic:")
for topic, count in sorted(topic_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {topic}: {count} questions")