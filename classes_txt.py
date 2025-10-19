# create_classes_txt.py
from tensorflow.keras.preprocessing.image import ImageDataGenerator

dataset_path = r"C:\Users\fatya\Documents\plantvillage"   # <-- same as before
datagen = ImageDataGenerator(validation_split=0.2)

tmp_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=1,
    class_mode='categorical',
    subset='training'
)

class_names = list(tmp_gen.class_indices.keys())
with open("classes.txt", "w", encoding="utf-8") as f:
    for c in class_names:
        f.write(c + "\n")

print("classes.txt created with", len(class_names), "classes.")
