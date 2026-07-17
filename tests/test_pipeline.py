import os
import sys
import json
import pytest
import numpy as np
from PIL import Image
import tensorflow as tf

# Ensure src path is in sys.path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import config
import model
import predict

def test_config_parameters():
    assert len(config.CLASSES) == 5
    assert config.IMG_SIZE == (100, 100)
    assert config.BATCH_SIZE == 16

def test_model_output_dimensions():
    # Test custom model Shape
    custom_model = model.get_custom_model(5)
    assert custom_model.output_shape == (None, 5)
    
    # Test transfer learning shape
    transfer_model = model.get_transfer_model(5)
    assert transfer_model.output_shape == (None, 5)

def test_model_forward_pass_and_probabilities():
    custom_model = model.get_custom_model(5)
    
    # Create fake batch input (shape 1, 100, 100, 3)
    fake_input = np.random.rand(1, 100, 100, 3).astype(np.float32) * 255.0
    preds = custom_model.predict(fake_input, verbose=0)[0]
    
    # Predictions should be 5 class probabilities
    assert len(preds) == 5
    # Sum should be approximately 1.0
    assert np.allclose(np.sum(preds), 1.0, atol=1e-5)
    # Range should be in [0, 1]
    assert np.all(preds >= 0.0)
    assert np.all(preds <= 1.0)

def test_class_mapping_loading(tmp_path):
    # Write a dummy class mapping file
    dummy_map = {"Apple": 0, "Banana": 1, "Orange": 2}
    map_file = tmp_path / "dummy_class_map.json"
    with open(map_file, "w") as f:
        json.dump(dummy_map, f)
        
    with open(map_file, "r") as f:
        loaded_map = json.load(f)
        
    assert loaded_map["Apple"] == 0
    assert loaded_map["Banana"] == 1
    assert "Orange" in loaded_map

def test_image_preprocessing_with_dummy_image(tmp_path):
    # Save a dummy random image to disc
    img_path = tmp_path / "dummy_fruit.png"
    img_data = np.random.randint(0, 255, (120, 120, 3), dtype=np.uint8)
    img = Image.fromarray(img_data)
    img.save(img_path)
    
    # Preprocess
    processed = predict.preprocess_image(str(img_path))
    
    # Verify shape and type
    assert processed.shape == (100, 100, 3)
    assert processed.dtype == np.float32
    # Check pixels range
    assert np.all(processed >= 0.0)
    assert np.all(processed <= 255.0)

def test_handle_invalid_image():
    # File not found
    with pytest.raises(FileNotFoundError):
        predict.preprocess_image("non_existent_file.jpg")
        
    # Invalid file type / corrupt image
    # Create an invalid text file pretending to be an image
    with open("temp_invalid.jpg", "w") as f:
        f.write("this is not a valid image file content")
        
    with pytest.raises(IOError):
        predict.preprocess_image("temp_invalid.jpg")
        
    if os.path.exists("temp_invalid.jpg"):
        os.remove("temp_invalid.jpg")

def test_prediction_formatting_and_top_pick(tmp_path):
    # Verify we return structured formats from predict
    # Save a mock image
    img_path = tmp_path / "mock_fruit.jpg"
    img_data = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    Image.fromarray(img_data).save(img_path)
    
    # Test predict results structure if best model is available
    if os.path.exists(config.BEST_MODEL_PATH):
        results = predict.predict_single_image(str(img_path))
        assert len(results) == 5
        assert 'class' in results[0]
        assert 'probability' in results[0]
        # Sum of probabilities across all predictions should be ~1.0
        total_prob = sum(res['probability'] for res in results)
        assert np.allclose(total_prob, 1.0, atol=1e-5)
