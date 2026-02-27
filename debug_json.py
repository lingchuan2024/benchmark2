import json

json_path = 'geometry_raw.json'

with open(json_path, 'r') as f:
    data = json.load(f)

print(f"Total items: {len(data)}")
ids = [item['id'] for item in data]
print(f"Sample IDs: {ids[:10]}")

target_ids = {'4', '92', '281', '348', '844'}
found_ids = [i for i in ids if i in target_ids]
print(f"Found target IDs: {found_ids}")
