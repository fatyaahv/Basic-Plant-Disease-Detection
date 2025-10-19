import streamlit as st
import numpy as np
import tensorflow as tf
from keras.models import load_model
from PIL import Image
import cv2
import os
from openai_integration import generate_disease_info, generate_solution
from dotenv import load_dotenv

# .env dosyasını yükle
load_dotenv()

# Başlık
st.set_page_config(page_title="Bitki Hastalık Tanı Sistemi")
st.title("🌿 Bitki Hastalık Tanı Sistemi")
st.markdown("📷 Görsel yükleyin, hastalığı tespit edelim ve çözüm önerisi sunalım!")

# Modeli yükle
@st.cache_resource
def load_plant_model():
    model = load_model("model.h5")  # model dosyanın adı
    return model

model = load_plant_model()

# Sınıf adları (örnek)
class_names = [
    "Apple Scab", "Apple Black Rot", "Apple Cedar Rust", "Healthy Apple",
    "Corn Cercospora", "Corn Common Rust", "Corn Northern Leaf Blight", "Healthy Corn",
    "Grape Black Rot", "Grape Esca", "Grape Leaf Blight", "Healthy Grape",
    "Potato Early Blight", "Potato Late Blight", "Healthy Potato",
    "Tomato Bacterial Spot", "Tomato Early Blight", "Tomato Late Blight",
    "Tomato Leaf Mold", "Tomato Septoria Leaf Spot", "Healthy Tomato"
]

# Görsel yükleme
uploaded_file = st.file_uploader("📤 Bir bitki yaprağı görseli yükleyin", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Yüklenen Görsel", use_column_width=True)

    # Görseli modele uygun boyuta getir
    img = image.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Tahmin yap
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions)

    st.subheader("🔍 Tahmin Sonucu:")
    st.success(f"📌 Hastalık: **{predicted_class}** \n\n🎯 Güven: %{round(confidence * 100, 2)}")

    # Bitki adı (otomatik çıkarılır)
    plant_name = predicted_class.split()[0]  # Örnek: "Tomato"

    # GPT ile açıklama al
    with st.spinner("🧠 Hastalık açıklaması hazırlanıyor..."):
        explanation = generate_disease_info(predicted_class, plant_name)

    st.subheader("🧠 Hastalık Açıklaması")
    st.write(explanation)

    # Butona tıklanınca çözüm önerisi getir
    if st.button("💡 Çözüm Önerisini Gör"):
        with st.spinner("📦 Çözüm önerisi getiriliyor..."):
            solution = generate_solution(predicted_class, plant_name)
        st.subheader("✅ Bitkiyi Nasıl İyileştirirsiniz?")
        st.write(solution)
