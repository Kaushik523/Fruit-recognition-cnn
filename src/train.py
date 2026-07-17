import os
import json
import tensorflow as tf
from tensorflow.keras import layers
import config
from model import get_custom_model, get_transfer_model

def train_model(model_type="custom"):
    # Set random seeds for absolute reproducibility
    tf.keras.utils.set_random_seed(config.SEED)
    
    print(f"Loading datasets for {model_type} training...")
    
    # Load training dataset
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        label_mode='int',
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=True
    )
    
    # Load validation dataset
    val_ds = tf.keras.utils.image_dataset_from_directory(
        config.VAL_DIR,
        label_mode='int',
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=False
    )
    
    # Show class mapping verification
    class_names = train_ds.class_names
    print(f"Loaded classes: {class_names}")
    
    # Create training data augmentation pipeline
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])
    
    # Apply training only augmentation (validation/testing must remain clean!)
    train_ds = train_ds.map(
        lambda x, y: (data_augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Optimize datasets performance using caching & prefetching
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    
    # Build chosen model architecture
    if model_type == "transfer":
        model = get_transfer_model(len(class_names))
    else:
        model = get_custom_model(len(class_names))
        
    model.summary()
    
    # Set up checkpoints and training control callbacks
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=config.BEST_MODEL_PATH,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=2,
            min_lr=1e-5,
            verbose=1
        )
    ]
    
    # Run training
    print("Beginning training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS,
        callbacks=callbacks
    )
    
    # Save the final model epoch state
    model.save(config.FINAL_MODEL_PATH)
    print(f"Final epoch model saved to: {config.FINAL_MODEL_PATH}")
    
    # Save training history JSON
    history_dict = history.history
    with open(config.TRAIN_HISTORY_PATH, "w") as f:
        json.dump(history_dict, f, indent=4)
    print(f"Training history saved to: {config.TRAIN_HISTORY_PATH}")
    
    print("Training process finished.")
    return history_dict

if __name__ == "__main__":
    train_model(model_type="transfer")
