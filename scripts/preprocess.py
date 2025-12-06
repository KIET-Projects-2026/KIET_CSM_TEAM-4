import os
import cv2

INPUT_DIR = r"C:\Users\prath\OneDrive\Documents\Desktop\emotion detection\archive (10)"
OUTPUT_DIR = r"C:\Users\prath\OneDrive\Documents\Desktop\emotion detection\processed"
IMG_SIZE = 48

def process_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    
    for emotion in os.listdir(input_folder):
        inf = os.path.join(input_folder, emotion)
        outf = os.path.join(output_folder, emotion)
        os.makedirs(outf, exist_ok=True)

        for file in os.listdir(inf):
            path = os.path.join(inf, file)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0
            
            cv2.imwrite(os.path.join(outf, file), img * 255)

    print("Processing completed for:", input_folder)

if __name__ == "__main__":
    print("Processing train...")
    process_folder(os.path.join(INPUT_DIR, "train"),
                   os.path.join(OUTPUT_DIR, "train"))

    print("Processing test...")
    process_folder(os.path.join(INPUT_DIR, "test"),
                   os.path.join(OUTPUT_DIR, "test"))

    print("ALL DONE!")
