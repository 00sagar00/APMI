import json
import os

print("="*60)
print("Checking Training Data in Current Project")
print("="*60)

# Check current directory
print(f"\nCurrent directory: {os.getcwd()}")

# Check if training_data folder exists
if os.path.exists('training_data'):
    print("\n✅ training_data folder found!")
    print("\nFiles in training_data:")
    for file in os.listdir('training_data'):
        file_size = os.path.getsize(f'training_data/{file}')
        print(f"  - {file} ({file_size} bytes)")
    
    # Load train.json
    train_path = 'training_data/train.json'
    if os.path.exists(train_path):
        print(f"\n📖 Loading {train_path}...")
        with open(train_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        
        print(f"\nData type: {type(train_data)}")
        
        if isinstance(train_data, list):
            print(f"Number of items: {len(train_data)}")
            
            if len(train_data) > 0:
                print(f"\n📝 First item structure:")
                first_item = train_data[0]
                print(f"Keys: {list(first_item.keys())}")
                print(f"\nFirst item content:")
                print(json.dumps(first_item, indent=2)[:500])
                
                print(f"\n📝 Sample questions (first 3):")
                for i, item in enumerate(train_data[:3]):
                    print(f"\n{i+1}. ", end="")
                    if isinstance(item, dict):
                        # Try to find question field
                        question = None
                        for key in ['question', 'text', 'input', 'query', 'content', 'instruction']:
                            if key in item:
                                question = item[key]
                                break
                        
                        if question:
                            print(f"Question: {question[:150]}...")
                        
                        # Try to find answer
                        answer = None
                        for key in ['answer', 'output', 'response', 'target']:
                            if key in item:
                                answer = item[key]
                                break
                        
                        if answer:
                            print(f"Answer: {answer[:150]}...")
                    else:
                        print(f"Item: {str(item)[:150]}...")
        
        elif isinstance(train_data, dict):
            print(f"Keys: {list(train_data.keys())}")
            for key in list(train_data.keys())[:3]:
                print(f"\n{key}: {str(train_data[key])[:200]}")
else:
    print("\n❌ training_data folder not found!")
    print("Looking for JSON files in current directory...")
    
    # Look for any JSON files
    json_files = [f for f in os.listdir('.') if f.endswith('.json')]
    if json_files:
        print(f"\nFound JSON files:")
        for f in json_files:
            print(f"  - {f}")
    else:
        print("No JSON files found in current directory.")

# Also check indices folder
print("\n" + "="*60)
print("Checking Indices Folder")
print("="*60)

if os.path.exists('indices'):
    print("\n✅ indices folder found!")
    print("Files in indices:")
    for file in os.listdir('indices'):
        print(f"  - {file}")
    
    # Check metadata.pkl in indices
    if os.path.exists('indices/metadata.pkl'):
        print("\n📖 Loading indices/metadata.pkl...")
        import pickle
        with open('indices/metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        print(f"Metadata keys: {list(metadata.keys())}")
        
        # Show first few question IDs from each topic
        for key in metadata.keys():
            if key.startswith('topic_'):
                if isinstance(metadata[key], dict):
                    topic_name = metadata[key].get('topic', key)
                    question_ids = metadata[key].get('question_ids', [])
                    print(f"\n{topic_name}: {len(question_ids)} questions")
                    print(f"  First 5 IDs: {question_ids[:5]}")
else:
    print("\n❌ indices folder not found!")