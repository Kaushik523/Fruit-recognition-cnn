import tensorflow as tf
from tensorflow.keras import layers, models
import config

def get_custom_model(num_classes=5):
    """
    Builds a custom CNN model for fruit recognition.
    """
    model = models.Sequential([
        # Data Rescaling
        layers.Rescaling(1./255, input_shape=config.IMG_SHAPE),
        
        # Conv Block 1
        layers.Conv2D(16, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Conv Block 2
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Conv Block 3
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense classification head
        layers.Flatten(),
        layers.Dense(128),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    return model

def get_transfer_model(num_classes=5):
    """
    Builds a MobileNetV2 transfer-learning model.
    """
    # Base MobileNetV2 model
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=config.IMG_SHAPE,
        include_top=False,
        weights='imagenet'
    )
    # Freeze the base
    base_model.trainable = False
    
    model = models.Sequential([
        # MobileNet V2 expects [-1, 1] inputs; Rescaling to match:
        layers.Rescaling(1./127.5, offset=-1.0, input_shape=config.IMG_SHAPE),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    return model

if __name__ == "__main__":
    # Test model shape compilation
    m = get_custom_model(5)
    m.summary()
    
    mt = get_transfer_model(5)
    mt.summary()
