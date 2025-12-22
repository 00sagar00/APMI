import json
from collections import defaultdict

# Load the dataset
with open("all_gfg_qna.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Helper to extract numeric prefix from question text
def remove_question_number(question):
    # assumes format like "33. Question text"
    parts = question.split(".", 1)
    if parts[0].isdigit() and len(parts) > 1:
        return parts[1].strip()
    return question.strip()

# Organize data by (topic, question_text_without_number)
grouped = defaultdict(list)
for entry in data:
    q_text = remove_question_number(entry["question"])
    grouped[(entry["topic"], q_text)].append(entry)

# Prepare cleaned dataset
cleaned = []
new_id = 1

for (topic, q_text), entries in grouped.items():
    original_ids = []
    question_text = entries[0]["question"]  # preserve original with number
    follow_up = entries[0].get("follow_up", None)
    unique_answers = set()  # to keep only distinct answers

    for e in entries:
        original_ids.append(e["id"])
        ans = e.get("answer", [])
        if isinstance(ans, str):
            unique_answers.add(ans.strip())
        elif isinstance(ans, list):
            for a in ans:
                unique_answers.add(a.strip())

    cleaned.append({
        "id": new_id,
        "original_ids": original_ids,
        "topic": topic,
        "question": question_text,
        "answers": list(unique_answers),
        "follow_up": follow_up
    })
    new_id += 1

# Save cleaned dataset
with open("all_gfg_qna_cleaned_unique.json", "w", encoding="utf-8") as f:
    json.dump(cleaned, f, indent=4, ensure_ascii=False)

print(f"Cleaning complete with unique answers. {len(cleaned)} entries saved to 'all_gfg_qna_cleaned_unique.json'.")
