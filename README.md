# U-Net Aerial Image Segmentation

This project implements a **U-Net based deep learning model** for semantic segmentation of aerial images using **TensorFlow and Keras**.

The model learns to generate **binary segmentation masks** from aerial images by identifying objects or regions of interest in the scene.

The project demonstrates a full deep learning pipeline including:

* dataset loading
* preprocessing
* U-Net architecture
* model training
* prediction and visualization

It is designed as a **computer vision portfolio project** and a learning resource for semantic segmentation.

---

# Project Overview

Semantic segmentation is a computer vision task where every pixel in an image is classified.

Unlike image classification, segmentation produces **pixel-level predictions**.

Example:

Input Image → Model → Predicted Mask

Each pixel is classified as either:

* foreground (object)
* background

This project uses the **U-Net architecture**, which is widely used in medical imaging, satellite imaging, and aerial scene analysis.

---

# U-Net Architecture

U-Net is an encoder–decoder convolutional neural network designed for image segmentation.

It consists of two main parts:

### Encoder (Contracting Path)

The encoder extracts hierarchical features using:

* convolution layers
* activation functions
* max pooling

This reduces spatial resolution while increasing feature depth.

### Bottleneck

The deepest layer captures high-level semantic information.

### Decoder (Expanding Path)

The decoder reconstructs the spatial resolution using:

* transposed convolution (upsampling)
* skip connections
* convolution layers

### Skip Connections

Feature maps from the encoder are concatenated with the decoder.

This helps the model recover spatial information lost during downsampling.

---

# Dataset Structure

The dataset should follow this structure:

```
dataset/
│
├── tile1
│   ├── images
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │
│   └── masks
│       ├── img1.png
│       ├── img2.png
│
├── tile2
│   ├── images
│   └── masks
```

Important notes:

* Images must be `.jpg`
* Masks must be `.png`
* Mask filenames must match image filenames

Example:

```
image → img1.jpg
mask  → img1.png
```

---

# Installation

Clone the repository:

```
git clone https://github.com/azizdeveci/unet-aerial-image-segmentation.git
```

Move into the project directory:

```
cd unet-aerial-image-segmentation
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Dependencies

Main libraries used in this project:

* TensorFlow
* NumPy
* OpenCV
* Matplotlib
* Scikit-learn

You can install them using:

```
pip install tensorflow numpy opencv-python matplotlib scikit-learn
```

---

# Training the Model

To train the model, run:

```
python train.py
```

During training the model will:

1. Load the dataset
2. Split data into training and validation sets
3. Train the U-Net model
4. Save the best model as

```
unet_best.h5
```

Training progress is monitored using:

* training loss
* validation loss

---

# Model Prediction

After training, the model generates segmentation masks for validation images.

The output visualization shows:

1. Input Image
2. Ground Truth Mask
3. Predicted Mask

This helps evaluate the model's segmentation performance.

![Prediction Example](results/prediction.png)
---

# Training Callbacks

The training process uses several useful callbacks:

### ModelCheckpoint

Saves the best performing model during training.

### ReduceLROnPlateau

Reduces the learning rate if validation loss stops improving.

### EarlyStopping

Stops training if the model stops improving, preventing overfitting.

---

# Example Output

The model produces segmentation predictions such as:

Input Image → Predicted Binary Mask

Example visualization includes:

* original aerial image
* ground truth mask
* predicted mask

---

# Possible Improvements

This project can be extended with:

* Dice Loss
* IoU evaluation metrics
* Data augmentation
* Attention U-Net
* Multi-class segmentation
* GPU optimization

These improvements can significantly increase segmentation performance.

---

# Applications

Semantic segmentation models like U-Net are used in many real-world applications:

* medical image segmentation
* satellite image analysis
* autonomous driving perception
* agricultural monitoring
* land use classification
* aerial object detection

---

# License

This project is released under the MIT License.

---

