import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img, array_to_img

# --- Create the data generator ---
data_generator_with_aug = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=[1.0, 1.3],
    horizontal_flip=True,
    fill_mode='nearest'
)

dataset_dir = 'dataset'

# --- Loop through each ISO folder ---
for class_folder in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, class_folder)
    if not os.path.isdir(class_path):
        continue

    print(f"\n🔹 Processing folder: {class_folder}...")

    # Extract ISO level (e.g. iso_50 → 50)
    iso_level = class_folder.split('_')[-1]

    # List only original images (exclude augmented)
    original_files = sorted([
        f for f in os.listdir(class_path)
        if f.endswith(('.jpg', '.png', '.jpeg')) and not f.startswith('iso_') or f.count('_') == 2
    ])

    print(f"Found {len(original_files)} original images")

    # Start numbering from 4 always (since first 3 are originals)
    start_index = 4

    for img_name in original_files:
        img_path = os.path.join(class_path, img_name)
        img = load_img(img_path)
        x = img_to_array(img)
        x = x.reshape((1,) + x.shape)

        print(f"  ↪ Augmenting {img_name} ...")

        for i, batch in enumerate(data_generator_with_aug.flow(x, batch_size=1)):
            save_name = f"iso_{iso_level}_{start_index}.jpg"
            save_path = os.path.join(class_path, save_name)
            array_to_img(batch[0]).save(save_path)

            print(f"     ✅ Created {save_name}")

            start_index += 1
            if i >= 19:  # generate 20 per original
                break

    print(f"✅ Completed folder: {class_folder}")
