import os

dataset_dir = "dataset"

for iso_folder in os.listdir(dataset_dir):
    iso_path = os.path.join(dataset_dir, iso_folder)
    if not os.path.isdir(iso_path):
        continue
    
    iso_number = iso_folder.replace("_iso","").replace("iso_","").replace("iso","")
    
    files = [f for f in os.listdir(iso_path) if f.lower().endswith(('.jpg','.jpeg','.png','.tiff'))]
    files.sort()
    
    for idx, filename in enumerate(files, start=1):
        ext = os.path.splitext(filename)[1].lower()
        new_name = f"iso_{iso_number}_{idx}{ext}"
        old_path = os.path.join(iso_path, filename)
        new_path = os.path.join(iso_path, new_name)
        os.rename(old_path, new_path)
    
    print(f"Renamed {len(files)} files in {iso_folder}")
