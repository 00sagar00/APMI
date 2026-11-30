import os
import glob

print("Looking for question files...")
print("="*50)

# Check current directory
print(f"Current directory: {os.getcwd()}")
print("\nFiles in current directory:")
for file in os.listdir('.'):
    print(f"  - {file}")

# Check models directory
if os.path.exists('models'):
    print("\nFiles in models directory:")
    for file in os.listdir('models'):
        print(f"  - {file}")

# Check models/semantic_index directory
if os.path.exists('models/semantic_index'):
    print("\nFiles in models/semantic_index directory:")
    for file in os.listdir('models/semantic_index'):
        print(f"  - {file}")

# Look for any JSON, CSV, or text files that might contain questions
print("\n" + "="*50)
print("Looking for question files (json, csv, txt, pkl)...")
print("="*50)

for pattern in ['*.json', '*.csv', '*.txt', '*.pkl']:
    files = glob.glob(f"**/{pattern}", recursive=True)
    for file in files:
        print(f"Found: {file}")