import os
import json
import random
import shutil
from PIL import Image
import config

def clean_and_verify_image(file_path):
    """
    Check if the image file can be opened and parsed by PIL.
    Returns True if valid, False otherwise.
    """
    try:
        with Image.open(file_path) as img:
            img.verify() # Verify image integrity
        # Try opening again and loading (verify doesn't load image data)
        with Image.open(file_path) as img:
            img.load()
            # Double check color mode and resize test
            if img.mode not in ('RGB', 'RGBA', 'L'):
                return False
        return True
    except Exception:
        return False

def prepare_splits():
    # Set random seed for reproducibility
    random.seed(config.SEED)
    
    # Establish processed directories
    for s_dir in [config.TRAIN_DIR, config.VAL_DIR, config.TEST_DIR]:
        if os.path.exists(s_dir):
            shutil.rmtree(s_dir)
        os.makedirs(s_dir, exist_ok=True)
        for class_name in config.CLASSES:
            os.makedirs(os.path.join(s_dir, class_name), exist_ok=True)

    print("Processing and building dataset splits...")
    
    # Track stats
    stats = {
        'train': {},
        'val': {},
        'test': {}
    }
    
    # Target image size
    target_size = config.IMG_SIZE
    
    # Iterate through classes
    for class_name in config.CLASSES:
        raw_train_class_dir = os.path.join(config.RAW_DATA_DIR, "Training", class_name)
        raw_test_class_dir = os.path.join(config.RAW_DATA_DIR, "Test", class_name)
        
        if not os.path.exists(raw_train_class_dir) or not os.path.exists(raw_test_class_dir):
            raise FileNotFoundError(f"Raw data for class {class_name} is missing. Please run download_data.py first.")
            
        # Get list of files, filter out hidden files
        train_files = [os.path.join(raw_train_class_dir, f) for f in os.listdir(raw_train_class_dir) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        test_files = [os.path.join(raw_test_class_dir, f) for f in os.listdir(raw_test_class_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                      
        # Clean images
        valid_train_files = [f for f in train_files if clean_and_verify_image(f)]
        valid_test_files = [f for f in test_files if clean_and_verify_image(f)]
        
        print(f"Class: {class_name}")
        print(f"  Valid Train files: {len(valid_train_files)} / {len(train_files)}")
        print(f"  Valid Test files: {len(valid_test_files)} / {len(test_files)}")
        
        if len(valid_train_files) < 250:
            raise ValueError(f"Not enough valid training images for class {class_name}. Required: 250, Found: {len(valid_train_files)}")
        if len(valid_test_files) < 50:
            raise ValueError(f"Not enough valid test images for class {class_name}. Required: 50, Found: {len(valid_test_files)}")
            
        # Shuffle
        random.shuffle(valid_train_files)
        random.shuffle(valid_test_files)
        
        # Subsample splits
        train_select = valid_train_files[:200]
        val_select = valid_train_files[200:250] # Select 50 for validation
        test_select = valid_test_files[:50] # Select 50 for test
        
        stats['train'][class_name] = len(train_select)
        stats['val'][class_name] = len(val_select)
        stats['test'][class_name] = len(test_select)
        
        # Function to process, resize and save images
        def save_processed_images(file_list, dest_folder):
            for i, src_path in enumerate(file_list):
                try:
                    with Image.open(src_path) as img:
                        # Convert to RGB if not already
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                        # Resize
                        img_resized = img.resize(target_size, Image.Resampling.LANCZOS)
                        # Save
                        dest_path = os.path.join(dest_folder, f"{class_name.replace(' ', '_')}_{i}.jpg")
                        img_resized.save(dest_path, "JPEG")
                except Exception as e:
                    print(f"  Failed to process {src_path}: {e}")

        # Process and save to directories
        save_processed_images(train_select, os.path.join(config.TRAIN_DIR, class_name))
        save_processed_images(val_select, os.path.join(config.VAL_DIR, class_name))
        save_processed_images(test_select, os.path.join(config.TEST_DIR, class_name))
        
    print("\nDataset split generation completed.")
    print("Class Distributions:")
    print("Train:", stats['train'])
    print("Val:", stats['val'])
    print("Test:", stats['test'])
    
    # Save statistics and class mapping
    # Sort classes alphabetically to ensure stable ordering
    sorted_classes = sorted(config.CLASSES)
    class_map = {name: i for i, name in enumerate(sorted_classes)}
    
    with open(config.CLASS_MAP_PATH, "w") as f:
        json.dump(class_map, f, indent=4)
    print(f"Class mapping saved to: {config.CLASS_MAP_PATH}")

if __name__ == "__main__":
    prepare_splits()
