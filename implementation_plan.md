# Implementation Plan - Fruit Recognition CNN

This plan details the steps to build a complete, reproducible convolutional neural network (CNN) image classification system for fruits on a CPU-only Windows host.

## User Review Required

> [!IMPORTANT]
> Since no GPU is available and we have 3.47 GB of available RAM, we must limit the dataset size to keep training times under 5 minutes and avoid Out-Of-Memory (OOM) errors. We will select 5 classes from the Fruits-360 dataset ('Apple Red 1', 'Banana', 'Orange', 'Strawberry', 'Grape Blue') and restrict training to a subset of images per class (e.g., 200 train, 50 validation, 50 test).

## Proposed Changes

### Configuration and Infrastructure

#### [NEW] requirements.txt
Specify all required Python packages with versions compatible with Python 3.12:
- tensorflow==2.16.1
- streamlit==1.35.0
- scikit-learn==1.5.0
- matplotlib==3.9.0
- pandas==2.2.2
- numpy==1.26.4
- pillow==10.3.0
- pytest==8.2.1
- kagglehub==0.2.7

#### [NEW] src/config.py
Define all global parameters:
- `SEED = 42`
- `CLASSES = ['Apple Red 1', 'Banana', 'Orange', 'Strawberry', 'Grape Blue']`
- `IMG_SIZE = (100, 100)`
- `BATCH_SIZE = 16`
- `EPOCHS = 10`
- `LEARNING_RATE = 0.001`
- `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `MODEL_DIR`, `REPORTS_DIR`, `FIGURES_DIR`

### Data Pipeline

#### [NEW] src/download_data.py
Script to programmatically download the dataset using `kagglehub.dataset_download("moltean/fruits")`.

#### [NEW] src/prepare_data.py
Script to parse the raw dataset:
1. Verify directories.
2. Select target classes.
3. Subsample images per class to 200 train, 50 validation, 50 test to keep training lightweight.
4. Clean and verify image integrity (e.g. using PIL to check if readable).
5. Output subsets to `data/processed/train`, `val`, `test`.
6. Save the `class_map.json` mapping.

### Model Architecture and Training

#### [NEW] src/model.py
Implement a simple CNN architecture:
- Rescaling layer (normalize pixels to [0, 1])
- Conv2D (16 filters, 3x3, relu) -> BatchNormalization -> MaxPooling2D
- Conv2D (32 filters, 3x3, relu) -> BatchNormalization -> MaxPooling2D
- Conv2D (64 filters, 3x3, relu) -> BatchNormalization -> MaxPooling2D
- Dropout (0.25)
- Flatten
- Dense (128 units, relu) -> Dropout (0.5)
- Dense (5 units, softmax)

#### [NEW] src/train.py
Train the model:
- Load datasets using `tf.keras.utils.image_dataset_from_directory`.
- Set up performance caching/prefetching.
- Add training-time augmentation layers (RandomFlip, RandomRotation, RandomZoom).
- Compile using Adam optimizer and SparseCategoricalCrossentropy loss.
- Callbacks: EarlyStopping (patience=3), ModelCheckpoint (save best only), ReduceLROnPlateau.
- Save best model, final model, and training history JSON.

### Evaluation and Prediction

#### [NEW] src/evaluate.py
Evaluate the trained model on test data:
- Compute overall accuracy and loss.
- Generate and save validation/training accuracy & loss curves.
- Calculate precision, recall, and F1 score per class.
- Compute confusion matrix and save its plot.
- Find and save examples of correct/incorrect predictions.

#### [NEW] src/predict.py
Module/script to run inference on single image paths.

### User Interface and Application

#### [NEW] app/streamlit_app.py
A web interface built with Streamlit:
- File uploader for image files.
- Displays uploaded image and predictions.
- Displays top 3 class probabilities.
- Shows yellow warning if confidence is lower than a threshold (e.g. 60%).

### Testing

#### [NEW] tests/test_pipeline.py
Write unit tests using pytest:
- Test image preprocessing size and normalization.
- Test model compiling and forward pass output shape and probability summation (~1.0).
- Test class mapping saving and loading.
- Test handling of corrupt image files.

## Verification Plan

### Automated Tests
Run pytest to verify the individual parts of the codebase:
```powershell
pytest tests/
```

### Manual Verification
1. Run data download and preparation:
```powershell
python src/download_data.py
python src/prepare_data.py
```
2. Run model training and validation:
```powershell
python src/train.py
```
3. Run model evaluation to generate figures:
```powershell
python src/evaluate.py
```
4. Run sample prediction:
```powershell
python src/predict.py --image_path path/to/sample_fruit.jpg
```
5. Launch the Streamlit application:
```powershell
streamlit run app/streamlit_app.py
```
Test with multiple sample images and ensure correctness.
