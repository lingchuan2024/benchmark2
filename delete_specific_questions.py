import json
import os

# IDs to delete
ids_to_delete = ['4', '92', '281', '348', '844']
json_path = 'geometry_raw.json'
images_dir = 'data/images'

# 1. Update JSON
if os.path.exists(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    initial_count = len(data)
    new_data = [item for item in data if item['id'] not in ids_to_delete]
    final_count = len(new_data)

    if initial_count != final_count:
        with open(json_path, 'w') as f:
            json.dump(new_data, f, indent=2)
        print(f"Updated {json_path}. Removed {initial_count - final_count} entries.")
    else:
        print(f"No entries found in {json_path} with specified IDs.")
else:
    print(f"{json_path} not found.")

# 2. Delete Images
deleted_images = []
for pid in ids_to_delete:
    img_path = os.path.join(images_dir, f"{pid}.png")
    if os.path.exists(img_path):
        os.remove(img_path)
        deleted_images.append(img_path)
        print(f"Deleted: {img_path}")
    else:
        print(f"Not found: {img_path}")

print(f"Total images deleted: {len(deleted_images)}")
