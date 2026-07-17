import os

# Random Seed
SEED = 42

# Selected classes from Fruits-360
CLASSES = ['Apple Red 1', 'Banana 1', 'Orange 1', 'Strawberry 1', 'Grape Blue 1']

# Image Settings
IMG_SIZE = (100, 100)
IMG_SHAPE = (100, 100, 3)

# Training Hyperparameters
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

TRAIN_DIR = os.path.join(PROCESSED_DATA_DIR, "train")
VAL_DIR = os.path.join(PROCESSED_DATA_DIR, "val")
TEST_DIR = os.path.join(PROCESSED_DATA_DIR, "test")

MODEL_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_fruit_model.keras")
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "final_fruit_model.keras")
CLASS_MAP_PATH = os.path.join(PROCESSED_DATA_DIR, "class_map.json")
TRAIN_HISTORY_PATH = os.path.join(MODEL_DIR, "train_history.json")

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
