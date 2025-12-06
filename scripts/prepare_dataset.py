import os
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt

# ---------------------------
# 1. SET YOUR DATASET PATHS
# ---------------------------

BASE_PATH = r"C:\Users\prath\OneDrive\Documents\Desktop\emotion detection\archive (10)"
TRAIN_PATH = BASE_PATH + r"\train"
TEST_PATH  = BASE_PATH + r"\test"

print("Dataset Loaded Successfully!")
print("Train Path:", TRAIN_PATH)
print("Test Path :", TEST_PATH)


# ---------------------------
# 2. FUNCTION: CHECK CORRUPTED IMAGES
# ---------------------------

def remove_corrupted_images(folder_path):
    removed = 0
    for root, dirs, files in os.walk(folder_path):
        for file in tqdm(files, desc=f"Checking {folder_path}"):
            file_path = os.path.join(root, file)
            try:
                image = cv2.imread(file_path)
                if image is None:
                    os.remove(file_path)
                    removed += 1
            except:
                os.remove(file_path)
                removed += 1
    print(f"Removed {removed} corrupted images from {folder_path}")


# ---------------------------
# 3. CLEAN THE DATASET
# ---------------------------

remove_corrupted_images(TRAIN_PATH)
remove_corrupted_images(TEST_PATH)


# ---------------------------
# 4. VISUALIZE SAMPLE IMAGES
# ---------------------------

def show_sample_images(folder_path, class_name, count=5):
    class_folder = os.path.join(folder_path, class_name)
    images = os.listdir(class_folder)[:count]

    plt.figure(figsize=(10,4))
    
    for i, img_name in enumerate(images):
        img_path = os.path.join(class_folder, img_name)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(1, count, i+1)
        plt.imshow(img)
        plt.title(class_name)
        plt.axis("off")

    plt.show()


# ---------------------------
# 5. DISPLAY SAMPLES
# ---------------------------

sample_classes = os.listdir(TRAIN_PATH)
print("Detected Emotion Classes:", sample_classes)

# Show samples from first class
if sample_classes:
    show_sample_images(TRAIN_PATH, sample_classes[0], count=5)
