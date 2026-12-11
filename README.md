# ✊🤚✌️ Rock-Paper-Scissors Image Classification using PyTorch

An end-to-end Deep Learning project that classifies hand gesture images into three categories: **Rock, Paper, and Scissors** using Convolutional Neural Networks (CNNs) and Transfer Learning.

The project explores custom CNN architecture development, transfer learning with EfficientNet-B0,B2, model evaluation, experiment tracking using TensorBoard, and model deployment through an interactive image prediction interface.

## 🚀 Project Overview

The objective of this project is to build an image classification model that can recognize Rock, Paper, and Scissors hand gestures from user-uploaded images.

The project implements two approaches:

1. **Custom CNN (TinyVGG):** Building and training a CNN model from scratch to understand image classification fundamentals.
2. **Transfer Learning (EfficientNet-B0, B2):** Using a pretrained EfficientNet-B0, B2 models and fine-tuning its classification head for the three target classes.

## ✨ Key Features

- Image classification into Rock, Paper, and Scissors.
- Custom CNN architecture based on TinyVGG.
- Transfer learning using pretrained EfficientNet-B0.
- Dataset organization and preprocessing.
- Training and testing using PyTorch.
- Model performance evaluation.
- Experiment tracking and visualization using TensorBoard.
- Prediction on custom uploaded images.
- Modular code organization for reusable components.

## 🛠️ Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image transformations and pretrained models |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| TensorBoard | Experiment tracking |
| PIL (Pillow) | Image processing |
| Gradio | Interactive model interface |

## 📂 Project Structure

```text
Rock-Paper-Scissors/
│
├── .gradio/
│
├── going_modular/
│
├── experiment_tracking_4.ipynb
├── going_modular_2.ipynb
├── model_deployment_5.ipynb
├── rock_paper_scissors_1.ipynb
├── transfer_learning_3.ipynb
│
├── helper_functions.py
├── split_dataset.py
├── README.md
└── .gitignore
```

### Notebook Description

| Notebook | Description |
|---|---|
| `rock_paper_scissors_1.ipynb` | Initial model development and image classification |
| `transfer_learning_3.ipynb` | Transfer learning using EfficientNet-B0,B2 |
| `experiment_tracking_4.ipynb` | Model experiment tracking using TensorBoard |
| `going_modular_2.ipynb` | Modular model development |
| `model_deployment_5.ipynb` | Model deployment and image prediction |

## 📊 Dataset

The dataset contains images belonging to three classes:

- Rock
- Paper
- Scissors

The images are organized into separate class folders and divided into training and testing datasets.

### Dataset Splitting

The original dataset is divided using an 80:20 training-to-testing ratio.

```text
data/
└── rock_paper_scissors/
    │
    ├── train/
    │   ├── rock/
    │   ├── paper/
    │   └── scissors/
    │
    ├── test/
    │   ├── rock/
    │   ├── paper/
    │   └── scissors/
    │
    ├── train_10_percent/
    ├── train_20_percent/
    └── test_10_percent/
```

Additional dataset subsets are created to experiment with different training dataset sizes.

Run the dataset preparation script:

```bash
python split_dataset.py
```

The script creates:
- 10% training dataset.
- 20% training dataset.
- 10% testing dataset.

**Note:** The original training and testing folders must be prepared before running the script.

## 🧠 Model Architecture

### 1. TinyVGG CNN

TinyVGG is a custom Convolutional Neural Network architecture used to learn image features and classify hand gestures.

The network uses:
- Convolutional layers for feature extraction.
- ReLU activation functions.
- Max pooling for spatial dimensionality reduction.
- Fully connected layers for classification.

### 2. EfficientNet-B2 (Transfer Learning)

EfficientNet-B2 is a pretrained convolutional neural network used for transfer learning.

The approach involves:

1. Loading pretrained EfficientNet-B0 weights.
2. Freezing the pretrained feature extraction layers.
3. Replacing the original classification head.
4. Adding a custom classification layer for three classes.
5. Training the modified classifier on the Rock-Paper-Scissors dataset.

This approach utilizes pretrained image features to build an image classifier.

## 📈 Experiment Tracking with TensorBoard

TensorBoard is used to monitor and visualize the model training process.

Tracked metrics include:

- Training Loss
- Testing Loss
- Training Accuracy
- Testing Accuracy

Launch TensorBoard:

```bash
tensorboard --logdir=runs
```

Open the following URL in your browser:

```text
http://localhost:6006
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Abhishek98negi/Rock-Paper-Scissors.git
```

### 2. Navigate to the Project Directory

```bash
cd Rock-Paper-Scissors
```

### 3. Create and Activate a Virtual Environment (Optional)

```bash
python -m venv .venv
```

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux/macOS:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies

Install all required Python libraries using the requirements file:

```bash
pip install -r requirements.txt
```

### 5. Launch Jupyter Notebook

```bash
jupyter model_deployment_5.ipynb
```

Open the notebooks to explore dataset preparation, model development, training, evaluation, and deployment.

## 🔍 Model Prediction

The trained model can be used to classify custom hand gesture images.

The prediction workflow:

1. Upload a hand gesture image.
2. Preprocess and resize the image.
3. Convert the image into a PyTorch tensor.
4. Pass the image through the trained model.
5. Obtain class probabilities and predicted class.
6. Display the classification result.

**Supported classes:**

- Rock
- Paper
- Scissors

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Deep Learning and Computer Vision.
- CNN architecture development using PyTorch.
- Transfer Learning and pretrained models.
- Image preprocessing and normalization.
- Dataset splitting and management.
- Model training and evaluation.
- Experiment tracking using TensorBoard.
- Modular code development.
- Deploying image classification models.


### Screenshots

![alt text](image.png)
![alt text](image-1.png)