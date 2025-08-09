import tensorflow as tf

# Paths
train_dir = "data/train"
test_dir = "data/test"

# Parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# 1. Training Dataset (80% Train + 20% Validation Split)
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Save class names before map/prefetch
class_names = train_ds.class_names
print("Classes:", class_names)

# 2. Test Dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# 3. Normalize Pixel Values (0–255 → 0–1)
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# 4. Prefetch for Performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)
   
from tensorflow import keras
from keras import layers, models
from keras.applications import MobileNetV2, VGG16
from keras.optimizers import Adam


# Number of classes
NUM_CLASSES = len(class_names)
IMG_SHAPE = (224, 224, 3)

# -----------------
# 1. MobileNetV2 Model
# -----------------
# mobilenet_base = MobileNetV2(input_shape=IMG_SHAPE, include_top=False, weights='imagenet')
# mobilenet_base.trainable = False  # Freeze base

# mobilenet_model = models.Sequential([
#     mobilenet_base,
#     layers.GlobalAveragePooling2D(),
#     layers.Dense(128, activation='relu'),
#     layers.Dropout(0.3),
#     layers.Dense(NUM_CLASSES, activation='softmax')
# ])

# mobilenet_model.compile(optimizer=Adam(1e-4),
#                         loss='sparse_categorical_crossentropy',
#                         metrics=['accuracy'])

#  print("\nTraining MobileNetV2...")
#  mobilenet_model.fit(train_ds, validation_data=val_ds, epochs=5)
#  mobilenet_model.save("mobilenet_model.h5")
#  mobilenet_base.trainable = True  # Unfreeze all layers
#  mobilenet_model.compile(optimizer=Adam(1e-5),
#                           loss='sparse_categorical_crossentropy',
#                           metrics=['accuracy'])
#  mobilenet_model.fit(train_ds, validation_data=val_ds, epochs=5)
# mobilenet_model.save("mobilenet_model.h5")

# -----------------
# 2. VGG16 Model
# -----------------
vgg_base = VGG16(input_shape=IMG_SHAPE, include_top=False, weights='imagenet')
vgg_base.trainable = False  # Freeze base

vgg_model = models.Sequential([
    vgg_base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

vgg_model.compile(optimizer=Adam(1e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

print("\nTraining VGG16...")
vgg_model.fit(train_ds, validation_data=val_ds, epochs=3)
vgg_model.save("vgg16_model.h5")


