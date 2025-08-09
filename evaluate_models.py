import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import numpy as np
import itertools
from sklearn.metrics import confusion_matrix, classification_report

# -----------------------
# 1. Paths & Parameters
# -----------------------
test_dir = "data/test"     # <-- apna test folder ka path
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# -----------------------
# 2. Load Test Dataset
# -----------------------
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False  # Important for correct predictions
)

class_names = test_ds.class_names
print("Classes:", class_names)

# Normalize (0-255 → 0-1)
normalization_layer = tf.keras.layers.Rescaling(1./255)
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# -----------------------
# 3. Load Trained Models
# -----------------------
mobilenet_model = load_model("mobilenet_model.h5")
vgg_model = load_model("vgg16_model.h5")

# -----------------------
# 4. Evaluate Models
# -----------------------
print("\nEvaluating MobileNetV2...")
mobilenet_loss, mobilenet_acc = mobilenet_model.evaluate(test_ds)
print(f"MobileNetV2 - Loss: {mobilenet_loss:.4f}, Accuracy: {mobilenet_acc:.4f}")

print("\nEvaluating VGG16...")
vgg_loss, vgg_acc = vgg_model.evaluate(test_ds)
print(f"VGG16 - Loss: {vgg_loss:.4f}, Accuracy: {vgg_acc:.4f}")

# -----------------------
# 5. Predictions & Confusion Matrix
# -----------------------
# Get true labels
y_true = np.concatenate([y for x, y in test_ds], axis=0)

# MobileNet predictions
mobilenet_preds = mobilenet_model.predict(test_ds)
mobilenet_y_pred = np.argmax(mobilenet_preds, axis=1)

# VGG predictions
vgg_preds = vgg_model.predict(test_ds)
vgg_y_pred = np.argmax(vgg_preds, axis=1)

# Confusion Matrix Plot Function
def plot_confusion_matrix(y_true, y_pred, classes, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    # Write numbers inside matrix
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()

# Plot confusion matrices
plot_confusion_matrix(y_true, mobilenet_y_pred, class_names, "MobileNetV2 Confusion Matrix")
plot_confusion_matrix(y_true, vgg_y_pred, class_names, "VGG16 Confusion Matrix")

# -----------------------
# 6. Classification Reports
# -----------------------
print("\nMobileNetV2 Classification Report:")
print(classification_report(y_true, mobilenet_y_pred, target_names=class_names))

print("\nVGG16 Classification Report:")
print(classification_report(y_true, vgg_y_pred, target_names=class_names))

# -----------------------
# 7. Comparison Bar Plot
# -----------------------
plt.figure(figsize=(6, 4))
models = ['MobileNetV2', 'VGG16']
accuracies = [mobilenet_acc, vgg_acc]
plt.bar(models, accuracies, color=['blue', 'green'])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.show()
