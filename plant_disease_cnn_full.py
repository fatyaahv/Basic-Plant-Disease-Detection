"""
Plant Disease Detection – CNN from scratch
Run inside your 'PlantProject' conda environment in Spyder.
"""

# ---------------- 1. Imports & GPU check ----------------
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

print("TensorFlow version:", tf.__version__)
print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))

# ---------------- 2. Paths & parameters -----------------
dataset_path = r"C:\Users\fatya\Documents\plantvillage"  #  <-- CHANGE THIS
img_height, img_width = 224, 224
batch_size = 32
val_split = 0.20
epochs = 30

# ---------------- 3. Data generators --------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=val_split,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=True
)

class_names = list(train_gen.class_indices.keys())
num_classes = len(class_names)
print("Detected classes:", class_names)

# ---------------- 4. Visual sanity check ---------------
images, labels = next(train_gen)
plt.figure(figsize=(8, 8))
for i in range(9):
    plt.subplot(3, 3, i+1)
    plt.imshow(images[i])
    plt.title(class_names[np.argmax(labels[i])], fontsize=8)
    plt.axis('off')
plt.tight_layout(); plt.show()

# ---------------- 5. Build CNN model --------------------
input_shape = (img_height, img_width, 3)
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),

    layers.Flatten(),

    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(num_classes, activation='softmax')
])

model.summary()

# ---------------- 6. Compile ----------------------------
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# ---------------- 7. Callbacks --------------------------
checkpoint_cb = callbacks.ModelCheckpoint(
    "best_cnn_model.h5", monitor="val_accuracy",
    save_best_only=True, verbose=1
)

earlystop_cb = callbacks.EarlyStopping(
    monitor="val_loss", patience=5,
    restore_best_weights=True, verbose=1
)

# ---------------- 8. Train ------------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs,
    callbacks=[checkpoint_cb, earlystop_cb]
)

# ---------------- 9. Plot learning curves ---------------
plt.figure(figsize=(8,4))
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.title('Accuracy')
plt.show()

plt.figure(figsize=(8,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.title('Loss')
plt.show()

# ---------------- 10. Evaluate & confusion matrix -------
val_loss, val_acc = model.evaluate(val_gen, verbose=0)
print(f"\nValidation accuracy: {val_acc:.2%}")

# Predict the entire validation set
val_gen.reset()
y_pred = model.predict(val_gen, verbose=0)
y_true = val_gen.classes
y_pred_labels = np.argmax(y_pred, axis=1)

print("\nClassification report:")
print(classification_report(y_true, y_pred_labels, target_names=class_names))

cm = confusion_matrix(y_true, y_pred_labels)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
plt.figure(figsize=(10,10)); disp.plot(xticks_rotation=90); plt.title("Confusion Matrix"); plt.show()

# ---------------- 11. Save final model ------------------
model.save("plant_disease_cnn_final.h5")
print("\nSaved final model to plant_disease_cnn_final.h5")
