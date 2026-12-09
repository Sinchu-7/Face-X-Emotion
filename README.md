# 🎭 Face-X-Emotion
### Real-Time Facial Emotion Recognition Using Deep Learning

Face-X-Emotion is an AI-powered facial emotion recognition web application that detects and analyzes human facial expressions using computer vision and deep learning techniques. It supports real-time webcam emotion detection and image-based emotion analysis, displaying predicted emotions and their confidence scores through an interactive web interface.

The project integrates **Flask, DeepFace, OpenCV, TensorFlow, and Convolutional Neural Networks (CNNs)** to demonstrate the practical application of artificial intelligence in facial expression recognition.

---

## 📌 Project Overview

Human facial expressions play an important role in communication. Face-X-Emotion aims to identify different emotional expressions by analyzing facial features from uploaded images and live webcam input.

The application uses Flask as its backend framework, OpenCV for image processing and webcam integration, and DeepFace for deep learning-based emotion analysis.

Additionally, the project includes a CNN-based model training pipeline to support custom model training, evaluation, and experimentation with facial emotion recognition.

## ✨ Features

- 🎥 **Real-Time Emotion Detection** – Analyze facial expressions using live webcam input.
- 🖼️ **Image-Based Emotion Analysis** – Upload images and identify facial emotions.
- 😊 **Emotion Classification** – Recognize seven emotion categories: Happy, Sad, Angry, Fear, Surprise, Neutral, and Disgust.
- 📊 **Confidence Scores** – Display confidence values associated with emotion predictions.
- 👤 **Face Detection** – Detect human faces in uploaded images and video frames.
- 🧠 **Deep Learning Integration** – Perform emotion analysis using DeepFace.
- 🔬 **CNN Model Training Pipeline** – Train and evaluate custom emotion recognition models.
- 🌐 **Interactive Web Interface** – Provide an accessible interface for image uploads and webcam detection.
- ⚡ **Flask Backend** – Manage HTTP requests, image processing, and prediction workflows.
- 📱 **Responsive Design** – Support different screen sizes and devices.

## 🛠️ Technologies Used

### Frontend
- HTML5
- CSS3
- JavaScript
- Responsive UI Components

### Backend
- Python
- Flask
- Flask APIs and HTTP Routes

### AI & Computer Vision
- DeepFace
- TensorFlow
- Keras
- Convolutional Neural Networks (CNN)
- OpenCV
- NumPy

### Development Tools
- Git
- GitHub
- Visual Studio Code
- Python Virtual Environment

## 🏗️ System Architecture

```text
                    USER
                      |
                      v
          +------------------------+
          |     Web Interface      |
          |     HTML, CSS, JS      |
          +------------------------+
                      |
                      v
          +------------------------+
          |     Flask Backend      |
          |   API / Request Handler|
          +------------------------+
                      |
             +--------+--------+
             |                 |
             v                 v
     +---------------+  +----------------+
     |    OpenCV     |  |    DeepFace    |
     | Image/Webcam  |  | Emotion Analysis|
     |  Processing   |  |                |
     +---------------+  +----------------+
             |                 |
             +--------+--------+
                      |
                      v
          +------------------------+
          |  Emotion Prediction    |
          |  Label + Confidence    |
          +------------------------+
                      |
                      v
          +------------------------+
          |  Frontend Results      |
          |  Visualization         |
          +------------------------+
```

## 🔄 How It Works

### 1. Input Collection
The application accepts input through two methods:
- Live webcam stream.
- Uploaded image containing one or more faces.

### 2. Image Processing
OpenCV processes the input image or webcam frames and prepares them for facial analysis.

### 3. Face Detection
The system identifies facial regions within the input image or video frame.

### 4. Emotion Analysis
DeepFace applies deep learning-based facial expression analysis to identify the emotional expressions of detected faces.

### 5. Prediction Generation
The application generates the following results:
- Predicted emotion.
- Emotion confidence score.
- Facial analysis information.

### 6. Result Visualization
The predicted emotion and associated confidence values are displayed through the web interface.

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Prerequisites
- Python 3.9 or later (depending on dependency compatibility).
- pip package manager.
- Git.
- Webcam (for real-time emotion detection).

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sinchu-7/Face-X-Emotion.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Face-X-Emotion
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

Use the appropriate Flask entry-point file configured in your project.

For example:

```bash
python app.py
```

### Step 7: Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

*Note: The application entry-point filename, dependency versions, and available routes should match the actual repository configuration.*

## 📂 Project Structure

```text
Face-X-Emotion/
│
├── app.py
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── models/
│   └── CNN model files
│
├── dataset/
│   └── Emotion dataset
│
├── tests/
│   └── Test files
│
├── venv/
│
└── README.md
```

*The structure above is a representative layout. Adjust it to reflect the actual folders and files in your repository.*

## 🚀 Applications

- Human-computer interaction.
- Emotion-aware user interfaces.
- Academic research and experimentation.
- Computer vision applications.
- AI-based facial expression analysis.
- Educational deep learning projects.

## 🔮 Future Enhancements

- Improve emotion classification accuracy.
- Enhance real-time webcam processing performance.
- Add multi-face emotion analysis.
- Develop a more advanced emotion visualization dashboard.
- Integrate additional CNN architectures.
- Support emotion analysis from video files.
- Improve model evaluation and performance metrics.

## ⚠️ Limitations

- Emotion predictions are estimates based on visible facial expressions and should not be treated as reliable indicators of a person's actual internal emotional state.
- Prediction accuracy may vary depending on lighting, image quality, facial positioning, and dataset limitations.
- Real-time performance depends on hardware capabilities.
- The system may produce incorrect predictions and should not be used for high-stakes decisions.

## 👩‍💻 Author

**Sinchana Poojary**

- GitHub: [@Sinchu-7](https://github.com/Sinchu-7)
- LinkedIn: [Sinchana Poojary](https://www.linkedin.com/in/sinchana-poojary)

## 📄 License

This project is developed for educational and academic purposes. Add an appropriate open-source license if you intend to distribute the project for reuse.

---

<p align="center">
  🎭 <b>Face-X-Emotion</b>
  <br>
  <i>Exploring Facial Expressions Through Artificial Intelligence</i>
</p>
