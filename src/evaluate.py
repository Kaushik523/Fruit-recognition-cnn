import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import config

def plot_training_curves():
    """
    Plots training and validation metrics from the saved history.
    """
    if not os.path.exists(config.TRAIN_HISTORY_PATH):
        print(f"History file not found: {config.TRAIN_HISTORY_PATH}. Skipping history plotting.")
        return
        
    with open(config.TRAIN_HISTORY_PATH, "r") as f:
        history = json.load(f)
        
    epochs = range(1, len(history['accuracy']) + 1)
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    
    # Plot Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['accuracy'], 'bo-', label='Training Accuracy')
    plt.plot(epochs, history['val_accuracy'], 'ro-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    acc_path = os.path.join(config.FIGURES_DIR, "accuracy_curve.png")
    plt.savefig(acc_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved accuracy curve: {acc_path}")
    
    # Plot Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['loss'], 'bo-', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'ro-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    loss_path = os.path.join(config.FIGURES_DIR, "loss_curve.png")
    plt.savefig(loss_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved loss curve: {loss_path}")

def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Generates and saves the confusion matrix plot.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    
    # Add text numbers in the cells
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
                     
    plt.ylabel('Ground Truth')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    cm_path = os.path.join(config.FIGURES_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved confusion matrix: {cm_path}")

def save_visual_examples(model, test_ds, class_names):
    """
    Saves visual lists of correct and incorrect prediction samples.
    """
    images_all = []
    labels_all = []
    preds_all = []
    probs_all = []
    
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        images_all.append(images.numpy())
        labels_all.append(labels.numpy())
        preds_all.append(preds.argmax(axis=1))
        probs_all.append(preds)
        
    images_all = np.concatenate(images_all, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)
    preds_all = np.concatenate(preds_all, axis=0)
    probs_all = np.concatenate(probs_all, axis=0)
    
    correct_idx = np.where(preds_all == labels_all)[0]
    incorrect_idx = np.where(preds_all != labels_all)[0]
    
    # helper plotting function
    def plot_sample_list(indices, file_name, title):
        if len(indices) == 0:
            return
        select_num = min(len(indices), 6)
        plt.figure(figsize=(12, 8))
        for i in range(select_num):
            idx = indices[i]
            img = images_all[idx].astype("uint8")
            true_label = class_names[labels_all[idx]]
            pred_label = class_names[preds_all[idx]]
            p_val = probs_all[idx][preds_all[idx]] * 100
            
            plt.subplot(2, 3, i + 1)
            plt.imshow(img)
            plt.title(f"True: {true_label}\nPred: {pred_label} ({p_val:.1f}%)")
            plt.axis('off')
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        save_path = os.path.join(config.FIGURES_DIR, file_name)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"Saved examples plot: {save_path}")

    plot_sample_list(correct_idx, "correct_predictions.png", "Sample Correct Predictions")
    plot_sample_list(incorrect_idx, "incorrect_predictions.png", "Sample Misclassified Predictions")

def run_evaluation():
    print("Loading test dataset and best saved model...")
    # Load class mapping
    if not os.path.exists(config.CLASS_MAP_PATH):
        raise FileNotFoundError(f"Class map not found: {config.CLASS_MAP_PATH}")
    with open(config.CLASS_MAP_PATH, "r") as f:
        class_map = json.load(f)
    # Sort class names matching the index mapping
    class_names = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]
    
    # Load model
    if not os.path.exists(config.BEST_MODEL_PATH):
        raise FileNotFoundError(f"Best model not found at: {config.BEST_MODEL_PATH}")
    model = tf.keras.models.load_model(config.BEST_MODEL_PATH)
    print("Model loaded successfully.")
    
    test_ds = tf.keras.utils.image_dataset_from_directory(
        config.TEST_DIR,
        label_mode='int',
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=False
    )
    
    # Overall evaluation
    loss, val_acc = model.evaluate(test_ds, verbose=1)
    print(f"Test Set Loss: {loss:.4f}")
    print(f"Test Set Accuracy: {val_acc:.4f}")
    
    # Prediction collation
    y_true = []
    y_pred = []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred.extend(preds.argmax(axis=1))
        y_true.extend(labels.numpy())
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Classification Report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\nClassification Report:")
    print(report)
    
    # Save textual report
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(config.REPORTS_DIR, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write("=== Fruit Recognition CNN Evaluation Report ===\n")
        f.write(f"Test Loss: {loss:.4f}\n")
        f.write(f"Test Accuracy: {val_acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
    print(f"Saved evaluation metrics report: {report_path}")
    
    # Generate Figures
    plot_training_curves()
    plot_confusion_matrix(y_true, y_pred, class_names)
    save_visual_examples(model, test_ds, class_names)
    print("Evaluation pipeline successfully executed!")

if __name__ == "__main__":
    run_evaluation()
