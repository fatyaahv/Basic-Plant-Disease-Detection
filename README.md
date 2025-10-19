🌿 Plant Disease Detection System

Overview:
This project is a Plant Disease Detection System that uses a Convolutional Neural Network (CNN) to classify plant leaf images into healthy or diseased categories. The system also provides disease explanations and treatment recommendations using OpenAI GPT integration.

It includes:

Training a CNN model from scratch.

Image preprocessing and augmentation.

Real-time prediction via a Streamlit web interface.

Automatic disease description and solution suggestions in Turkish.

This project was supported by TÜBİTAK 2209-A, a leading scientific research funding program in Turkey that promotes innovation and development in science and technology.

Repository Structure
PlantDiseaseDetection/
│
├── app.py                        # Main Streamlit web app
├── classes_txt.py                # Generates classes.txt from dataset
├── classes.txt                   # Contains all plant disease class names
├── model_loader.py               # Loads trained CNN model
├── openai_integration.py         # Functions for GPT-powered disease info & solutions
├── plant_disease_cnn_full.py     # Trains CNN model from scratch
├── plant_disease_cnn_final.h5    # Final trained CNN model
├── best_cnn_model.h5             # Best checkpoint model during training
├── plant_disease_preprocessing.py# Preprocessing & data augmentation
└── dataset/                      # PlantVillage dataset (not included due to size)

File Descriptions
1. app.py

Main Streamlit application that allows users to upload leaf images.

Workflow:

Load trained CNN model (model.h5) using @st.cache_resource.

Preprocess uploaded image (resize, normalize).

Make prediction and show disease name and confidence.

Extract plant name from prediction.

Call OpenAI API to generate disease explanation (generate_disease_info) and solution (generate_solution).

Output:

Disease prediction with confidence.

Disease description.

Step-by-step treatment and prevention instructions.

2. classes_txt.py

Generates classes.txt from dataset directories.

Steps:

Uses ImageDataGenerator to read dataset directory.

Extracts class names.

Saves class names in classes.txt.

Purpose: Ensures consistent mapping between model predictions and class labels.

3. model_loader.py

Loads the trained CNN model (plant_disease_cnn_final.h5) globally.

Uses get_model() to avoid repeated loading, improving performance.

Clears Keras backend session to prevent memory issues.

Connection: Called by app.py if you want optimized model loading.

4. openai_integration.py

Integrates OpenAI GPT for generating disease explanations and solutions.

Functions:

generate_disease_info(disease_name, plant_name) → brief technical description in Turkish.

generate_solution(disease_name, plant_name) → step-by-step actionable treatment.

Requires .env file with OPENAI_API_KEY.

Connection: Called by app.py after prediction.

5. plant_disease_cnn_full.py

Trains a CNN model from scratch using the PlantVillage dataset.

Workflow:

Load dataset using ImageDataGenerator with augmentation.

Build CNN architecture: 3 Conv2D layers + BatchNorm + MaxPooling → Dense layers → Softmax output.

Compile with Adam optimizer and categorical_crossentropy.

Train using callbacks:

ModelCheckpoint → saves best model as best_cnn_model.h5.

EarlyStopping → stops training if validation loss stops improving.

Plot accuracy/loss curves and confusion matrix.

Save final model as plant_disease_cnn_final.h5.

Output: plant_disease_cnn_final.h5 (used for predictions in app.py).

6. plant_disease_preprocessing.py

Handles image preprocessing and augmentation before training.

Steps:

Normalize images (rescale=1./255).

Apply augmentation: rotation, zoom, horizontal flip.

Create training and validation generators.

Preview a batch of images for sanity check.

Connection: Used before plant_disease_cnn_full.py to prepare data.

7. classes.txt

Text file listing all class labels.

Example content:

Apple Scab
Apple Black Rot
Healthy Tomato
Potato Late Blight


Ensures consistency between predictions and human-readable labels.

8. Models

best_cnn_model.h5 → best checkpoint during training.

plant_disease_cnn_final.h5 → final trained CNN model used for predictions.

Setup & Installation

Clone the repository

git clone https://github.com/yourusername/PlantDiseaseDetection.git
cd PlantDiseaseDetection


Create Conda environment

conda create -n plant_env python=3.10
conda activate plant_env


Install dependencies

pip install tensorflow keras numpy matplotlib pillow opencv-python streamlit python-dotenv openai


Prepare .env file

OPENAI_API_KEY=your_openai_api_key


Dataset

Download PlantVillage dataset and place in dataset/ or adjust paths in plant_disease_cnn_full.py and plant_disease_preprocessing.py.

Running the App
streamlit run app.py


Upload a leaf image.

See predicted disease, confidence, explanation, and solution.

How Files Connect

plant_disease_preprocessing.py → prepares images for training.

plant_disease_cnn_full.py → trains CNN → saves plant_disease_cnn_final.h5.

model_loader.py → loads trained model efficiently.

classes_txt.py → generates classes.txt for mapping predictions.

app.py → handles prediction, displays results, calls OpenAI.

openai_integration.py → provides disease explanation & solution.

Result

Users can upload a leaf image and instantly:

Identify the disease.

Get confidence score.

Receive a clear explanation of the disease.

Obtain a step-by-step solution to treat the plant.
