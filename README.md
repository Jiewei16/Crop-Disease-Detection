# Crop Disease Detection System with Explainable AI (XAI)

## Project Overview
This repository contains the source code for an automated crop disease identification system developed as part of my **Final Year Project (FYP)**. The system is designed to assist the Malaysian agricultural sector by providing rapid, accurate, and—most importantly—**transparent** disease diagnosis using Deep Learning.

The core challenge addressed here is "Black Box" AI; by integrating **Explainable AI (XAI)**, the system visualizes the decision-making process, allowing users to see exactly which features of a leaf (e.g., spots, discoloration) the model is prioritizing.

---

## Technical Stack
* **Programming:** Python 3.12.12
* **Deep Learning:** PyTorch, Torchvision, CNN Transfer Learning (ResNet18, MobileNetV2, Custom Train from Scratch CNN)
* **Data Science:** NumPy, Pandas, Scikit-learn
* **XAI Techniques:** Grad-CAM (Gradient-weighted Class Activation Mapping)
* **Environment:** Anaconda on Windows 11
* **Hardware Acceleration:** Trained on **NVIDIA GeForce RTX 5050 GPU** (CUDA 12.8)

---

## Methodology: CRISP-DM Framework
I applied the **CRISP-DM** (Cross-Industry Standard Process for Data Mining) methodology to ensure the project met both technical and business requirements:

1.  **Business Understanding:** Identifying the economic impact of crop disease in Malaysia.
2.  **Data Understanding:** Analyzing leaf datasets for diverse environmental conditions.
3.  **Data Preparation:** Implementing image augmentation and normalization for PyTorch tensors.
4.  **Modeling:** Benchmarking **ResNet** and **YOLOv8** architectures.
5.  **Evaluation:** Measuring performance via Precision, Recall, and F1-Score, alongside XAI validation.

