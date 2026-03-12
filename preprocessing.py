import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

IMG_SIZE = 32
NUM_CLASSES = 10
DEV_RATIO = 0.1
TEST_RATIO = 0.1 
SEED = 42

LABEL_MAP = {
    "airplane": 0, "automobile": 1, "bird": 2, "cat": 3, "deer": 4,
    "dog": 5, "frog": 6, "horse": 7, "ship": 8, "truck": 9
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "train")
CSV_PATH = os.path.join(BASE_DIR, "trainLabels.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "cifar10_processed.npz")

def one_hot(labels, num_classes):
    m = labels.shape[0]
    Y = np.zeros((m, num_classes), dtype=np.float32)
    Y[np.arange(m), labels] = 1.0
    return Y

def load_labels(csv_path):
    df = pd.read_csv(csv_path)
    image_ids = df["id"].values
    labels_str = df["label"].values
    labels_int = np.array([LABEL_MAP[l] for l in labels_str], dtype=np.int64)
    return image_ids, labels_int


def load_images(image_ids, image_dir):
    X = np.zeros((len(image_ids), IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)

    for i, img_id in enumerate(tqdm(image_ids, desc=f"Loading images from {image_dir}")):
        img_path = os.path.join(image_dir, f"{img_id}.png")
        img = cv2.imread(img_path)

        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        img = img.astype(np.float32) / 255.0
        
        X[i] = img

    return X

def train_dev_test_split(X, Y, dev_ratio=0.1, test_ratio=0.1, seed=42):
    np.random.seed(seed)
    m = X.shape[0]
    perm = np.random.permutation(m)
    
    test_size = int(m * test_ratio)
    dev_size = int(m * dev_ratio)
    
    test_idx = perm[:test_size]
    dev_idx = perm[test_size : test_size + dev_size]
    train_idx = perm[test_size + dev_size:]

    return (X[train_idx], Y[train_idx], 
            X[dev_idx], Y[dev_idx], 
            X[test_idx], Y[test_idx])

if __name__ == "__main__":
    image_ids, labels_int = load_labels(CSV_PATH)

    X = load_images(image_ids, TRAIN_DIR)

    Y = one_hot(labels_int, NUM_CLASSES)

    X_train, Y_train, X_dev, Y_dev, X_test, Y_test = train_dev_test_split(
        X, Y, dev_ratio=DEV_RATIO, test_ratio=TEST_RATIO, seed=SEED
    )

    print("\nPreprocessing complete.")
    print(f"X_train: {X_train.shape} (N, H, W, C)")
    print(f"Y_train: {Y_train.shape}")
    print(f"X_dev:   {X_dev.shape}")
    print(f"X_test:  {X_test.shape}")

    print(f"\nSaving to {OUTPUT_FILE}")
    np.savez_compressed(OUTPUT_FILE, 
                        X_train=X_train, Y_train=Y_train, 
                        X_dev=X_dev, Y_dev=Y_dev, 
                        X_test=X_test, Y_test=Y_test)
    print("Saved!")