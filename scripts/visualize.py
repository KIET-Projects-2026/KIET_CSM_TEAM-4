import os
import cv2
import matplotlib.pyplot as plt

def show_samples(folder, count=9):
    images = []
    labels = os.listdir(folder)

    for label in labels:
        class_path = os.path.join(folder, label)
        if not os.path.isdir(class_path):
            continue
        for img_name in os.listdir(class_path)[:count]:
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                images.append((img, label))
            if len(images) == count:
                break
        if len(images) == count:
            break

    plt.figure(figsize=(8, 8))
    for i, (img, label) in enumerate(images):
        plt.subplot(3, 3, i + 1)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(label)
        plt.axis('off')
    plt.show()


if __name__ == "__main__":
    show_samples("train")
