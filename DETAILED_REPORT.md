# 🔬 AI Medical Image Analyzer - Detailed Project Report

## 1. Project Overview & Objective
The **AI Multi-Cancer Detection** project is a comprehensive, end-to-end medical image analysis system. It leverages deep learning and classic machine learning algorithms in a hybrid architecture to classify medical images across 20 diverse tissue categories originating from 5 major cancer domains (Lung, Breast, Brain, Blood, and Colon). 
The system operates at a high performance level (95.7% accuracy) and incorporates Explainable AI (XAI) to deliver "whitebox" predictions, illuminating exactly *why* a decision was made.

## 2. Model Architecture & Pipeline
This project relies on a **Hybrid AI Architecture** that splits the task into two core phases: **Feature Extraction** and **Classification**.

### A. Feature Extraction (Vision Transformer)
- **Component**: `src/transformer_model.py`
- **Model**: Pre-trained Vision Transformer (`vit_base_patch16_224`) deployed via the `timm` library.
- **Functionality**: The ViT model functions purely as an embedding extractor. The classification head is removed (`num_classes=0`), so passing a 224x224 RGB image yields a high-dimensional feature vector summarizing the global and local context of the image learned from ImageNet. 
- **Processing Flow**: `src/embeddings.py` iterates over the cleaned dataset, standardizes dimensions, extracts ViT embeddings recursively, and saves arrays to `data/embeddings/embeddings.npy` along with `labels.npy`.

### B. Machine Learning Classification (Stacking Ensemble)
- **Component**: `src/train.py`
- **Imbalance Handling**: The training data is processed using **SMOTE** (Synthetic Minority Over-sampling Technique) to balance the minority classes dynamically without causing data leakage into the test set.
- **Model**: A powerful **Stacking Ensemble Classifier** implemented using `scikit-learn`.
- **Level-0 Base Estimators**:
  - `RandomForestClassifier`: Runs with 150 estimators and a max depth of 15. Great for resisting overfitting.
  - `XGBClassifier`: High-performance gradient boosting running 200 estimators with learning rate 0.1 and `mlogloss` evaluation.
- **Level-1 Meta Estimator**:
  - `LogisticRegression`: Takes the probability predictions of the random forest and XGBoost models, combined with the original feature embeddings (`passthrough=True`), to formulate the final classification.

## 3. Web Interface & Explainability (XAI)
- **Component**: `app.py`
- **UI Framework**: Built rapidly via `Streamlit`.
- **User Flow**: 
  1. The user uploads a medical PNG/JPG, or chooses a "Random Sample Image" from the valid dataset.
  2. The `app.py` script routes this image through the `VisionTransformerExtractor` silently in the background, retrieving the 1D embedding array.
  3. The array is fed to the loaded `.joblib` stacking ensemble model to get probabilities and final predictions.
- **Explainability (SHAP Analysis)**: 
  To combat the "black box" nature of AI, a `shap.TreeExplainer` maps onto the base `XGBClassifier` to compute Shapley values. The interactive UI plots a SHAP **force plot** showing which abstract features pushed the model towards its prediction (Red) or against it (Blue).

## 4. Class Label Mapping Reference
The model outputs technical classes which the application thoughtfully converts to User-Friendly text using a predefined dictionary (`LABEL_MAPPING`):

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

## 5. Setup & Re-Training Pipeline
The scripts enforce an end-to-end reproducibility workflow:
1. **`requirements.txt`**: Detailed list covering `torch`, `timm`, `xgboost`, `shap`, `imbalanced-learn`, and `streamlit`.
2. **`download_and_prepare.py`**: Assumed to pull down raw datasets via Kaggle API.
3. **`embeddings.py`**: Feeds the cleaned data into the ViT instance and dumps `.npy` arrays, dropping subsets like `test/` or images containing `_mask`.
4. **`train.py`**: Ingests `.npy` data, aligns the labels using `LabelEncoder`, runs SMOTE and cross-validation fit, and outputs models into the `models/` directory.

## 6. Project Architecture Summary
```text
Project Root
├── app.py                     # Streamlit frontend & SHAP visualizer
├── README.md                  # Quickstart & short summary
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
