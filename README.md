# Transfer Learning for Image Classification (Dogs vs Cats)

## Project Overview

This project demonstrates how a pre-trained convolutional neural network can be adapted to solve a custom image classification problem using **transfer learning**. The goal was to build an accurate and interpretable image classifier while following best practices such as data augmentation, two-phase training, and proper evaluation.

The model was trained to classify images of **cats and dogs** using a pre-trained **ResNet50** model.

---

## Dataset

* **Dataset:** Kaggle Dogs vs Cats dataset
* **Classes:** Cats, Dogs
* **Data Split:** Training, Validation, and Test sets
* Images were resized to 224×224 and normalized before training.

---

## Model Architecture

* **Base Model:** ResNet50 (pre-trained on ImageNet, `include_top=False`)
* **Custom Head:**

  * Global Average Pooling
  * Dense layer with ReLU activation
  * Dropout for regularization
  * Sigmoid output layer for binary classification

---

## Training Strategy

The model was trained in **two phases**:

### Phase 1 – Feature Extraction

* The ResNet50 base was frozen.
* Only the custom classification head was trained.
* This allowed the model to learn task-specific patterns without disturbing pre-trained features.

### Phase 2 – Fine-Tuning

* The top layers of ResNet50 were unfrozen.
* The model was trained again using a very low learning rate.
* This helped refine high-level features for better performance.

---

## Evaluation Results

The final model was evaluated on a held-out test set.

* **Test Accuracy:** ~78.6%
* **Metrics Used:** Accuracy, Precision, Recall, F1-score
* **Confusion Matrix:** Generated to analyze class-wise performance

---

## Model Interpretability (Grad-CAM)

Grad-CAM visualizations were generated for multiple test images to understand where the model focuses while making predictions.
The heatmaps show that the model attends to meaningful regions such as the animal’s face and body, indicating sensible feature learning.

---

## Baseline Comparison

A simple CNN trained from scratch typically underperforms on this dataset due to limited data and lack of pre-trained features.
Using transfer learning with ResNet50 resulted in faster convergence and better performance compared to a baseline CNN approach.

---

## Saved Model

The final trained model is included in the repository:

* `resnet50_final.h5`

This model can be loaded directly using Keras for inference or further fine-tuning.

---

## Project Files

* `notebook.ipynb` – Complete end-to-end implementation
* `resnet50_final.h5` – Trained model weights
* `requirements.txt` – Required Python libraries
* `README.md` – Project documentation

---

## How to Run

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
2. Open and run the notebook:

   ```bash
   jupyter notebook notebook.ipynb
   ```

---

## Conclusion

This project demonstrates the practical use of transfer learning for image classification, highlighting the benefits of pre-trained models, fine-tuning strategies, and interpretability techniques such as Grad-CAM.
