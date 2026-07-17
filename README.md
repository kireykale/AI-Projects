# 🚗 Vehicle & Number Plate Detection System

A real-time computer vision application that detects **vehicles** and **license plates** using **YOLO26**, processes video streams with **OpenCV**, and provides an interactive interface through **Streamlit**.

This project demonstrates the complete machine learning workflow—from data collection and annotation to model training and deployment.

---

## 📌 Project Overview

The goal of this project is to build an end-to-end vehicle and number plate detection system capable of processing images, videos, and live camera feeds in real time.

The workflow includes:

- 📸 Data collection
- 🏷️ Image annotation
- 🧹 Data preprocessing
- 🤖 YOLO26 model training
- 🎥 Real-time detection with OpenCV
- 🌐 Streamlit web application for visualization

---

## ✨ Features

- Detects multiple vehicles in real time
- Detects vehicle number plates
- Supports images, videos, and webcam input
- Interactive Streamlit interface
- Fast inference using YOLO26
- Modular and easy-to-extend project structure

---

## 🛠️ Tech Stack

- **Python**
- **YOLO26**
- **OpenCV**
- **Streamlit**
- **NumPy**
- **Pandas**
- **Ultralytics**

---

## 📂 Project Pipeline

```text
Data Collection
        │
        ▼
Image Annotation
        │
        ▼
Data Preprocessing
        │
        ▼
YOLO26 Training
        │
        ▼
Model Evaluation
        │
        ▼
OpenCV Real-Time Detection
        │
        ▼
Streamlit Deployment
```

---

## 📁 Project Structure

```text
Vehicle-NumberPlate-Detection/
│
├── dataset/
│   ├── images/
│   ├── labels/
│   └── data.yaml
│
├── models/
│
├── app.py
├── detect.py
├── train.py
├── requirements.txt
├── README.md
└── runs/
```

---

## 🚀 Installation

Clone the repository:

git clone https://github.com/kireykale/AI-Projects.git

Move into the project directory

Install dependencies:
pip install uv
uv init
uv sync
##activate virtual environment
uv add ultralytics opencv-python streamlit

---

## ▶️ Run the Application

Launch the Streamlit app:

streamlit run final_app.py

## 🧠 Model Training

Train the YOLO26 model:

the model already exists with best weights in the path

path = "first version yolo26n\detect\custom_yolo26\weights\best.pt"

---

## 📊 Results

The model successfully detects:

- 🚗 Cars
- 🚌 Buses
- 🚚 Trucks
- 🏍️ Motorcycles
- 🔢 Vehicle number plates

Performance depends on dataset quality, annotation accuracy and training configuration.

---

## 📈 Future Improvements

- License plate text recognition (OCR)
- Vehicle tracking across frames
- Speed estimation
- Traffic analytics dashboard
- Cloud deployment
- Mobile-friendly interface

---

## 🎯 What I Learned

This project helped me gain hands-on experience with:

- Building custom computer vision datasets
- Image annotation best practices
- Data preprocessing techniques
- Training custom YOLO models
- Real-time object detection using OpenCV
- Developing interactive ML applications with Streamlit
- End-to-end machine learning deployment

---

## 🤝 Contributing

Contributions, suggestions, and feedback are welcome.

Feel free to fork the repository and submit a pull request.

---

## 📬 Connect With Me

If you'd like to discuss AI, Computer Vision, or Machine Learning, feel free to connect with me on LinkedIn or GitHub.

I'm continuously learning, building, and sharing my journey in AI.
