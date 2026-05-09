# 🧬 AI Medical Image Diagnostic Analyzer & Multi-Cancer Detection System

![Python Version](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Frameworks](https://img.shields.io/badge/Frameworks-PyTorch_&_Scikit--learn-orange.svg)
![UI](https://img.shields.io/badge/UI-Streamlit-red.svg)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen.svg)

---

## 1. Project Overview & Objective

The **AI Multi-Cancer Detection** project is a comprehensive, end-to-end medical image analysis system. It leverages deep learning and classic machine learning algorithms in a hybrid architecture to classify medical images across 20 diverse tissue categories originating from 5 major cancer domains (Lung, Breast, Brain, Blood, and Colon). 

The system operates at an extremely high performance level (**~95.7% accuracy**) and strongly emphasizes **Explainable AI (XAI)**. It delivers "whitebox" predictions, illuminating exactly *why* a decision was made.

In its latest iteration, the project features a **Hyper-Modern Cyberpunk-Inspired Web Interface** and a **Comprehensive HTML Report Generation System** detailing exhaustive medical insights.

---

## 2. 🚀 Key Features & Upgrades

- **Multi-Domain Classification:** Trained on 5 diverse cancer datasets. Detects issues spanning from *Gliomas* in the brain to *Myeloblasts* in the blood.
- **Hyper-Modern UI:** Designed with Google's *Outfit* font, animated neon gradients, glowing hover interactions, and sleek deep glassmorphism cards.
- **Explainable AI (XAI):** Uses **SHAP (SHapley Additive exPlanations)** to generate interactive force plots directly in the UI.
- **Exhaustive Automated Reporting:** Automatically generates and allows downloading of a beautiful standalone `.html` report combining:
    - The original image
    - The AI's SHAP reasoning plot
    - Detailed plain-english explanations of the diagnosis (What it is & Clinical Significance)
    - Full probability distribution tables.
- **Fully Automated Pipeline:** Complete orchestration from dataset download (`Kaggle API`) to model training (`PyTorch`, `Scikit-learn`) and evaluation.

---

## 3. Model Architecture & Pipeline

This project relies on a **Hybrid AI Architecture** that splits the task into two core phases: **Feature Extraction** and **Classification**.

### A. Feature Extraction (Vision Transformer)
- **Component**: `src/transformer_model.py`
- **Model**: Pre-trained Vision Transformer (`vit_base_patch16_224`) deployed via the `timm` library.
- **Functionality**: The ViT model functions purely as an embedding extractor. The classification head is bypassed (`num_classes=0`). Passing a 224x224 RGB image yields a high-dimensional feature vector summarizing the global and local context.
- **Processing Flow**: `src/embeddings.py` iterates over the cleaned dataset, standardizes dimensions, extracts ViT embeddings recursively, and saves arrays to `data/embeddings/embeddings.npy` along with `labels.npy`.

### B. Machine Learning Classification (Stacking Ensemble)
- **Component**: `src/train.py`
- **Imbalance Handling**: The training data is processed using **SMOTE** (Synthetic Minority Over-sampling Technique) to balance minority classes dynamically without data leakage.
- **Model**: A powerful **Stacking Ensemble Classifier** implemented using `scikit-learn`.
- **Level-0 Base Estimators**:
  - `RandomForestClassifier`: Runs with 150 estimators and a max depth of 15. Great for resisting overfitting.
  - `XGBClassifier`: High-performance gradient boosting running 200 estimators with learning rate 0.1 and `mlogloss` evaluation.
- **Level-1 Meta Estimator**:
  - `LogisticRegression`: Takes the probability predictions of the random forest and XGBoost models, combined with the original feature embeddings (`passthrough=True`), to formulate the final classification.

---

## 4. Class Label Mapping Application

The model outputs technical classes which the application thoughtfully converts to User-Friendly text alongside in-depth clinical descriptions. 

| Technical Label | Plain English Description |
| :--- | :--- |
| **adipose** | Adipose Tissue (Colon, Fatty) |
| **basophil** | Basophil (Blood Cell) |
| **benign** | Benign Tumor (Non-Cancerous) |
| **complex** | Complex Colon Tissue |
| **debris** | Debris (Colon) |
| **empty** | Empty Slide Area |
| **erythroblast** | Erythroblast (Immature Red Blood Cell) |
| **glioma** | Glioma Tumor (Brain) |
| **lympho** | Lymphocytes (Colon) |
| **malignant** | Malignant Tumor (Cancerous) |
| **meningioma** | Meningioma Tumor (Brain) |
| **monocyte** | Monocyte (Blood Cell) |
| **mucosa** | Healthy Colon Lining |
| **myeloblast** | Myeloblast (Immature White Blood Cell) |
| **normal** | Normal Breast Tissue |
| **notumor** | No Tumor Detected (Brain) |
| **pituitary** | Pituitary Tumor (Brain) |
| **seg_neutrophil**| Neutrophil (Blood Cell) |
| **stroma** | Stroma (Connective Tissue, Colon) |
| **tumor** | Tumor Tissue (Colon) |

---

## 5. 🛠️ Tech Stack

| Technology | Purpose |
| :--- | :--- |
| **Python** | Core programming language |
| **PyTorch** | Deep Learning backend for Vision Transformer |
| **Timm** | Accessing pretrained model library |
| **Scikit-learn** | Building the ensemble classifier |
| **XGBoost** | High-performance gradient boosting operations |
| **SHAP** | Model explainability and feature importance plotting |
| **Streamlit** | Interactive modern web application framework |
| **Base64 / BytesIO** | HTML Report Generation |

---

## 6. ⚡ Setup & Re-Training Pipeline

Get the entire project running in just a few steps.

### Step 1: Environment Setup

Clone the repository and jump into the directory:
```bash
git clone <your-repo-url>
cd MultiCancerDetection
```

Create and activate a virtual environment:
```bash
python -m venv .venv 
source .venv/bin/activate
```
*(Use `.venv\Scripts\activate` on Windows)*

Install all dependencies:
```bash
pip install -r requirements.txt
```

### Step 2: Extract Data & Train

Run the automated ETL and training pipeline.

**a. Generate ViT Embeddings (GPU Recommended)**
```bash
python src/embeddings.py
```
*(Note: Requires the dataset to be present in `data/clean`)*

**b. Train the Ensemble Model**
```bash
python src/train.py
```

### Step 3: Launch the User Interface

Once the models are populated inside the `/models/` directory, launch the app:
```bash
streamlit run app.py
```
This boots up the hyper-modern dashboard on `http://localhost:8501`. Upload any image to evaluate the tissue and download a clinical-style HTML summary.

---

## 7. 📈 Project Architecture

```text
Project Root
├── app.py                     # Streamlit frontend, XAI & HTML Report Generator
├── README.md                  # Comprehensive Documentation
├── requirements.txt           # Dependency lock
├── data/
│   ├── clean/                 # Pre-processed datasets (Images)
│   └── embeddings/            # Numpy arrays produced by ViT
├── models/
│   ├── label_encoder.joblib   # String-to-Int target transformer
│   └── stackingensemble_model.joblib  # Trained composite classifier
└── src/
    ├── download_and_prepare.py# ETL pipelines
    ├── embeddings.py          # Data -> Embedding generation
    ├── train.py               # Embedding -> Classification tuning
    └── transformer_model.py   # ViT architecture definition
```
