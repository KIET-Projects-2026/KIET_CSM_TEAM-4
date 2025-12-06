import os
import cv2
from collections import Counter

DATASET_PATH = r"C:\Users\prath\OneDrive\Documents\Desktop\emotion detection\archive (10)\train"

def count_classes(dataset_path):
    classes = os.listdir(dataset_path)
    counts = {}
    for cls in classes:
        folder = os.path.join(dataset_path, cls)
        counts[cls] = len(os.listdir(folder))
    return counts

def check_image_sizes(dataset_path):
    sizes = Counter()
    for cls in os.listdir(dataset_path):
        folder = os.path.join(dataset_path, cls)
        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                sizes[img.shape] += 1
    return sizes

if __name__ == "__main__":
    print("Class Counts:", count_classes(DATASET_PATH))
    print("Image Sizes Found:", check_image_sizes(DATASET_PATH))
