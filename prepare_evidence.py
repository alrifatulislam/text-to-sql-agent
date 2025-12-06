import os
import json
from datasets import load_from_disk

# Load dataset
print("Loading BIRD dataset...")
dataset = load_from_disk('data/bird')

# Create evidence store directory
os.makedirs('data/evidence_store', exist_ok=True)

# Process and save evidence by database
evidence_by_db = {}

print("Processing evidence...")
for item in dataset['train']:
    db_id = item['db_id']
    
    if db_id not in evidence_by_db:
        evidence_by_db[db_id] = []
    
    evidence_by_db[db_id].append({
        'question': item['question'],
        'evidence': item['evidence'],
        'sql': item['SQL']
    })

# Save evidence files
print("Saving evidence files...")
for db_id, evidence_list in evidence_by_db.items():
    output_path = f'data/evidence_store/{db_id}.json'
    with open(output_path, 'w') as f:
        json.dump(evidence_list, f, indent=2)
    print(f"Saved evidence for {db_id}: {len(evidence_list)} examples")

print(f"\nEvidence preparation complete!")
print(f"Total databases: {len(evidence_by_db)}")