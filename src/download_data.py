import os
import shutil
import kagglehub
import config

def download_and_extract_subset():
    print("Downloading Fruits-360 dataset via kagglehub...")
    # This downloads the dataset without requiring Kaggle API credentials
    downloaded_path = kagglehub.dataset_download("moltean/fruits")
    print(f"Dataset downloaded to cache at: {downloaded_path}")
    
    # Locate training and test directories in the downloaded folder
    dataset_root = None
    for root, dirs, files in os.walk(downloaded_path):
        if "Training" in dirs and "Test" in dirs:
            dataset_root = root
            break
            
    if not dataset_root:
        # Fallback if names are lowercase
        for root, dirs, files in os.walk(downloaded_path):
            lower_dirs = [d.lower() for d in dirs]
            if "training" in lower_dirs and "test" in lower_dirs:
                dataset_root = root
                break

    if not dataset_root:
        raise FileNotFoundError(f"Could not find Training and Test directories anywhere in downloads: {downloaded_path}")
        
    print(f"Dataset root identified as: {dataset_root}")
    
    # Locate subdirectories (supporting multi-case)
    src_train = None
    src_test = None
    for d in os.listdir(dataset_root):
        if d.lower() == "training":
            src_train = os.path.join(dataset_root, d)
        elif d.lower() == "test":
            src_test = os.path.join(dataset_root, d)
                
    print(f"Source Training Path: {src_train}")
    print(f"Source Test Path: {src_test}")
    
    # Destination directories in our raw data path
    dest_train = os.path.join(config.RAW_DATA_DIR, "Training")
    dest_test = os.path.join(config.RAW_DATA_DIR, "Test")
    
    os.makedirs(dest_train, exist_ok=True)
    os.makedirs(dest_test, exist_ok=True)
    
    # Copy only selected classes to save disk space and improve speed
    for class_name in config.CLASSES:
        print(f"Copying raw files for class: {class_name}...")
        
        # Training subset
        s_class_train = os.path.join(src_train, class_name)
        d_class_train = os.path.join(dest_train, class_name)
        if os.path.exists(s_class_train):
            if os.path.exists(d_class_train):
                shutil.rmtree(d_class_train)
            shutil.copytree(s_class_train, d_class_train)
            print(f"  Copied training files to {d_class_train}")
        else:
            print(f"  Warning: Training directory for class {class_name} not found at {s_class_train}")
            
        # Test subset
        s_class_test = os.path.join(src_test, class_name)
        d_class_test = os.path.join(dest_test, class_name)
        if os.path.exists(s_class_test):
            if os.path.exists(d_class_test):
                shutil.rmtree(d_class_test)
            shutil.copytree(s_class_test, d_class_test)
            print(f"  Copied test files to {d_class_test}")
        else:
            print(f"  Warning: Test directory for class {class_name} not found at {s_class_test}")
            
    print("Raw dataset subset setup completed successfully!")

if __name__ == "__main__":
    download_and_extract_subset()
