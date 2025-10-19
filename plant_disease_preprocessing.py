import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Step 1: Set your dataset path (change this to match your PC)
dataset_path = r'C:\Users\fatya\Documents\plantvillage'

# Step 2: Set image size and batch size
img_height, img_width = 224, 224
batch_size = 32

# Step 3: Create a data generator with augmentation
datagen = ImageDataGenerator(
    rescale=1./255,           # normalize pixel values
    validation_split=0.2,     # 80% training, 20% validation
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# Step 4: Create training generator
train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# Step 5: Create validation generator
val_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=True
)

# Step 6: Get class labels
class_names = list(train_generator.class_indices.keys())
print(f"Detected Classes: {class_names}")


# Preview a batch of training images
images, labels = next(train_generator)

# Plot 9 sample images
plt.figure(figsize=(10, 10))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(images[i])
    label_index = np.argmax(labels[i])
    plt.title(class_names[label_index])
    plt.axis('off')
plt.tight_layout()
plt.show()
