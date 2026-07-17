import os
import json
import argparse
import numpy as np
from PIL import Image
import tensorflow as tf
import config

def preprocess_image(image_path):
    """
    Loads, crops, and resizes an image to the expected shape.
    Throws ValueError / IOError if file is invalid.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")
        
    try:
        with Image.open(image_path) as img:
            # Convert to RGB state
            if img.mode != 'RGB':
                img = img.convert('RGB')
            # Resize
            img_resized = img.resize(config.IMG_SIZE, Image.Resampling.LANCZOS)
            img_array = np.array(img_resized, dtype=np.float32)
            return img_array
    except Exception as e:
        raise IOError(f"Failed to process image file: {e}")

def predict_single_image(image_path, model_path=config.BEST_MODEL_PATH):
    """
    Performs inference on a single image and returns class projections.
    """
    # 1. Preprocess
    img_array = preprocess_image(image_path)
    # Expand dims to batch size 1 (1, 100, 100, 3)
    img_batch = np.expand_dims(img_array, axis=0)
    
    # 2. Load model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    # 3. Load class map
    if not os.path.exists(config.CLASS_MAP_PATH):
        raise FileNotFoundError(f"Class mapping file not found at: {config.CLASS_MAP_PATH}")
    with open(config.CLASS_MAP_PATH, "r") as f:
        class_map = json.load(f)
    
    # Sort class names matching their indices
    class_names = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]
    
    # 4. Predict
    predictions = model.predict(img_batch, verbose=0)[0]
    
    # Sort predictions by probability descending
    top_indices = np.argsort(predictions)[::-1]
    
    results = []
    for idx in top_indices:
        results.append({
            'class': class_names[idx],
            'probability': float(predictions[idx])
        })
        
    return results

def main():
    parser = argparse.ArgumentParser(description="Inference script for Fruit Recognition CNN.")
    parser.add_argument("--image_path", type=str, required=True, help="Absolute/relative path to fruit image")
    parser.add_argument("--model_path", type=str, default=config.BEST_MODEL_PATH, help="Path to keras model file")
    
    args = parser.parse_args()
    
    try:
        predictions = predict_single_image(args.image_path, args.model_path)
        
        print("\n=== Fruit Recognition Predictions ===")
        print(f"Top Pick: {predictions[0]['class']} ({predictions[0]['probability']*100:.2f}%)")
        print("\nTop 3 Predictions List:")
        for i, res in enumerate(predictions[:3]):
            print(f"{i+1}. {res['class']}: {res['probability']*100:.2f}%")
            
    except Exception as e:
        print(f"Prediction Error: {e}")

if __name__ == "__main__":
    main()
