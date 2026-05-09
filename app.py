# app.py

import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import shap
import matplotlib.pyplot as plt
import random
import sys
import base64
from io import BytesIO

# --- App Configuration ---
st.set_page_config(
    page_title="AI Medical Image Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Hyper-Modern Stylish UI/UX Styling ---
st.markdown("""
<style>
    /* Import Google Font (Outfit) for an ultra-modern tech feel */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
    }
    
    /* Clean up the Streamlit UI elements for a Native App feel */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Vibrant animated gradient for the main title */
    h1 {
        background: -webkit-linear-gradient(45deg, #f43f5e, #8b5cf6, #3b82f6, #14b8a6) !important;
        background-size: 300% 300% !important;
        animation: vibrant-gradient 6s ease infinite !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        font-weight: 800 !important;
        letter-spacing: -1px !important;
        margin-bottom: 20px !important;
        font-size: 3rem !important;
        border-bottom: none !important;
    }
    
    @keyframes vibrant-gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Deep Glassmorphism for metrics and info blocks */
    div[data-testid="stMetric"], .stAlert {
        background: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(20px) saturate(150%) !important;
        border-radius: 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3) !important;
        color: #e2e8f0 !important;
        overflow: hidden !important;
        position: relative !important;
    }
    
    /* Inner glow effect for cards */
    div[data-testid="stMetric"]::before, .stAlert::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
    }
    
    div[data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 800 !important;
        font-size: 2.5rem !important;
    }
    
    /* Neon glowing button styling */
    .stButton>button, .stDownloadButton>button {
        border-radius: 12px !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        border: 1px solid rgba(139, 92, 246, 0.3) !important;
        background: linear-gradient(180deg, rgba(139, 92, 246, 0.1) 0%, rgba(139, 92, 246, 0.05) 100%) !important;
        color: #c4b5fd !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
    }
    .stButton>button:hover, .stDownloadButton>button:hover {
        background: linear-gradient(135deg, #8b5cf6 0%, #3b82f6 100%) !important;
        color: #ffffff !important;
        border-color: transparent !important;
        transform: translateY(-3px) scale(1.02) !important;
        box-shadow: 0 10px 25px -5px rgba(139, 92, 246, 0.5) !important;
    }
    
    /* Cyberpunk file uploader */
    [data-testid="stFileUploadDropzone"] {
        border-radius: 16px !important;
        border: 2px dashed rgba(56, 189, 248, 0.3) !important;
        background: rgba(15, 23, 42, 0.4) !important;
        backdrop-filter: blur(10px) !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stFileUploadDropzone"]:hover {
        border-color: #38bdf8 !important;
        background: rgba(56, 189, 248, 0.05) !important;
        box-shadow: inset 0 0 20px rgba(56, 189, 248, 0.1) !important;
    }
    
    /* Paragraphs and minor text */
    p {
        color: #cbd5e1 !important;
        font-weight: 300 !important;
    }
</style>
""", unsafe_allow_html=True)

# Ensure src/ is in the python path for absolute imports
base_dir = Path(__file__).resolve().parent
sys.path.append(str(base_dir / "src"))
from transformer_model import VisionTransformerExtractor

# --- USER-FRIENDLY LABEL MAPPING ---
# This dictionary translates the model's technical labels into plain English.
LABEL_MAPPING = {
    'adipose': 'Adipose Tissue (Colon, Fatty)',
    'basophil': 'Basophil (Blood Cell)',
    'benign': 'Benign Tumor (Non-Cancerous)',
    'complex': 'Complex Colon Tissue',
    'debris': 'Debris (Colon)',
    'empty': 'Empty Slide Area',
    'erythroblast': 'Erythroblast (Immature Red Blood Cell)',
    'glioma': 'Glioma Tumor (Brain)',
    'lympho': 'Lymphocytes (Colon)',
    'malignant': 'Malignant Tumor (Cancerous)',
    'meningioma': 'Meningioma Tumor (Brain)',
    'monocyte': 'Monocyte (Blood Cell)',
    'mucosa': 'Healthy Colon Lining',
    'myeloblast': 'Myeloblast (Immature White Blood Cell)',
    'normal': 'Normal Breast Tissue',
    'notumor': 'No Tumor Detected (Brain)',
    'pituitary': 'Pituitary Tumor (Brain)',
    'seg_neutrophil': 'Neutrophil (Blood Cell)',
    'stroma': 'Stroma (Connective Tissue, Colon)',
    'tumor': 'Tumor Tissue (Colon)'
}

# --- DISEASE / TISSUE DESCRIPTIONS ---
DESCRIPTION_MAPPING = {
    'adipose': '''<h3>Adipose Tissue (Fat Cells)</h3>
<p><strong>What is it?</strong> Adipose tissue is a connective tissue consisting mainly of fat cells (adipocytes). It is a normal structural component found throughout the body, including the layers surrounding the colon.</p>
<p><strong>Clinical Significance:</strong> The presence of adipose tissue in this sample is a normal anatomical finding. Pathologists often analyze the interface between tumors and adipose tissue to determine "tumor invasion" or stage of the disease.</p>''',

    'basophil': '''<h3>Basophil (White Blood Cell)</h3>
<p><strong>What is it?</strong> Basophils are a rare type of white blood cell produced in the bone marrow. They contain granules filled with histamine and heparin, playing a crucial role in immune and allergic responses.</p>
<p><strong>Clinical Significance:</strong> An abnormal concentration (basophilia) in tissue can indicate an active allergic reaction, parasitic infection, or severe inflammatory cascade.</p>''',

    'benign': '''<h3>Benign Tumor</h3>
<p><strong>What is it?</strong> A benign tumor is a mass of cells that lack the ability to invade neighboring tissue or metastasize (spread) throughout the body. While it consists of abnormal cell growth, it is explicitly non-cancerous.</p>
<p><strong>Clinical Significance:</strong> The prognosis for benign tissue is generally excellent. While not cancerous, benign tumors may still require monitoring or surgical removal if they grow large enough to compress surrounding organs.</p>''',

    'complex': '''<h3>Complex Tissue Structures</h3>
<p><strong>What is it?</strong> Complex tissue represents regions of the colon with highly disorganized or multifaceted cellular structures, often lacking standard architectural patterns.</p>
<p><strong>Clinical Significance:</strong> "Complex" indicates an area of interest requiring careful pathological review. It might represent severe inflammation, atypical hyperplasia, or developing pre-cancerous dysplasia.</p>''',

    'debris': '''<h3>Cellular Debris</h3>
<p><strong>What is it?</strong> Debris refers to fragmented, necrotic (dead), or broken-down cellular material resulting from cell death and tissue breakdown.</p>
<p><strong>Clinical Significance:</strong> High amounts of debris often signify substantial tissue damage, rapid cellular turnover, aggressive inflammation, or "necrosis". In cancer pathology, it can indicate rapidly growing tumors that have outpaced their blood supply.</p>''',

    'empty': '''<h3>Empty Field</h3>
<p><strong>What is it?</strong> The analyzed area contains no discernible tissue structures or significant biological material. It primarily represents the background slide.</p>
<p><strong>Clinical Significance:</strong> This finding has no clinical implication.</p>''',

    'erythroblast': '''<h3>Erythroblast</h3>
<p><strong>What is it?</strong> An erythroblast is an immature red blood cell normally found exclusively in the bone marrow before maturing and entering the bloodstream.</p>
<p><strong>Clinical Significance:</strong> Finding erythroblasts in peripheral tissue can signify the bone marrow is under severe stress, compensating for severe anemia, hypoxia, or hematological disorders.</p>''',

    'glioma': '''<h3>Glioma (Brain Tumor)</h3>
<p><strong>What is it?</strong> A glioma is a type of primary central nervous system tumor originating from glial cells, the supportive tissue of the brain and spinal cord.</p>
<p><strong>Clinical Significance:</strong> Gliomas require serious neurological attention. They are graded from I (benign, slow-growing) to IV (highly malignant and aggressive like glioblastoma). Immediate oncological consultation is required.</p>''',

    'lympho': '''<h3>Lymphocytes</h3>
<p><strong>What is it?</strong> Lymphocytes are specialized white blood cells that act as the primary operators of the adaptive immune system.</p>
<p><strong>Clinical Significance:</strong> Dense aggregations of lymphocytes in tissue usually denote an active immune response due to infections, autoimmune diseases, or an immune reaction attempting to target tumor cells.</p>''',

    'malignant': '''<h3>Malignant Tumor (Cancer)</h3>
<p><strong>What is it?</strong> Malignant tissue consists of cancer cells characterized by uncontrolled, rapid division, structural abnormalities, and the aggressive ability to invade surrounding healthy tissue and spread.</p>
<p><strong>Clinical Significance:</strong> This is a definitive indication of cancer. The diagnosis necessitates immediate comprehensive oncological evaluation to determine the stage and treatment plan (surgery, chemotherapy, radiation).</p>''',

    'meningioma': '''<h3>Meningioma (Brain/Spinal Tumor)</h3>
<p><strong>What is it?</strong> A meningioma is a tumor that forms on the meninges, the protective tissue encasing the brain and spinal cord. It is the most common type of primary brain tumor.</p>
<p><strong>Clinical Significance:</strong> Most are non-cancerous (benign) and grow slowly. However, they can compress brain tissue causing neurological symptoms. Treatment often involves monitoring or surgical removal.</p>''',

    'monocyte': '''<h3>Monocyte</h3>
<p><strong>What is it?</strong> Monocytes are large white blood cells that circulate in the blood before migrating into tissues to differentiate into macrophages to consume pathogens.</p>
<p><strong>Clinical Significance:</strong> Elevated monocytes suggest a chronic immune response, active inflammation, or indicate the body's recovery phase from an infection or injury.</p>''',

    'mucosa': '''<h3>Normal Mucosa</h3>
<p><strong>What is it?</strong> The mucosa is the healthy innermost mucous membrane lining of the colon, functioning to absorb nutrients and secrete mucus.</p>
<p><strong>Clinical Significance:</strong> A positive finding indicating the epithelial architecture in this region is intact without signs of ulceration, inflammation, or precancerous changes.</p>''',

    'myeloblast': '''<h3>Myeloblast</h3>
<p><strong>What is it?</strong> Myeloblasts are highly immature white blood cells that normally reside only in the bone marrow.</p>
<p><strong>Clinical Significance:</strong> The presence of myeloblasts in peripheral circulation or tissue is highly abnormal and is a defining hallmark of Acute Myeloid Leukemia (AML) or myelodysplastic syndromes.</p>''',

    'normal': '''<h3>Normal Healthy Tissue</h3>
<p><strong>What is it?</strong> The tissue morphology, cell structures, and architectural arrangement are entirely consistent with healthy biology.</p>
<p><strong>Clinical Significance:</strong> An ideal finding, largely ruling out the presence of malignancies or significant inflammatory diseases in the analyzed sample.</p>''',

    'notumor': '''<h3>No Tumor Detected</h3>
<p><strong>What is it?</strong> The analyzed neurological tissue exhibits standard structures without any evidence of neoplastic (tumor) cell growth.</p>
<p><strong>Clinical Significance:</strong> A favorable finding indicating apparently healthy brain tissue without signs of cancerous masses.</p>''',

    'pituitary': '''<h3>Pituitary Tumor</h3>
<p><strong>What is it?</strong> A pituitary tumor is an abnormal growth in the pituitary gland, the base-of-brain organ regulating major endocrine systems.</p>
<p><strong>Clinical Significance:</strong> While typically benign (adenomas), they can cause profound issues by causing massive hormonal imbalances or physically compressing the optic nerves leading to vision loss.</p>''',

    'seg_neutrophil': '''<h3>Segmented Neutrophil</h3>
<p><strong>What is it?</strong> Fully mature white blood cells acting as the "first responders" of the immune system against infections.</p>
<p><strong>Clinical Significance:</strong> In tissue samples, a heavy infiltration is the classic signature of acute inflammation, acting bacterial infection, or abscess formation.</p>''',

    'stroma': '''<h3>Stroma (Connective Tissue)</h3>
<p><strong>What is it?</strong> Stroma is the supportive connective tissue framework of biological organs, including blood vessels and fibroblasts.</p>
<p><strong>Clinical Significance:</strong> Stroma is a normal finding, but pathologists study its structure as cancer cells often manipulate stroma to build new blood vessels or create dense scar tissue around themselves.</p>''',

    'tumor': '''<h3>General Tumor / Neoplasm</h3>
<p><strong>What is it?</strong> A broad classification for an abnormal mass of tissue resulting from uncontrolled cell division.</p>
<p><strong>Clinical Significance:</strong> This overarching classification demands further pathological differentiation to definitively determine if it is benign or malignant, which governs the clinical prognosis and treatment.</p>'''
}

# --- Asset Loading ---
@st.cache_resource
def load_assets():
    """Loads all necessary models, data, and the SHAP explainer."""
    models_dir = base_dir / "models"
    data_dir = base_dir / "data" / "clean"
    
    try:
        model = joblib.load(models_dir / "stackingensemble_model.joblib")
        
        # --- MONKEY PATCH FOR SCIKIT-LEARN COMPATIBILITY ---
        # The pickled LogisticRegression model might be missing the 'multi_class' attribute
        # depending on which version of scikit-learn unpickles it. We patch it here.
        if hasattr(model, 'final_estimator_') and not hasattr(model.final_estimator_, 'multi_class'):
            setattr(model.final_estimator_, 'multi_class', 'auto')
        for name, est in getattr(model, 'named_estimators_', {}).items():
            if not hasattr(est, 'multi_class'):
                setattr(est, 'multi_class', 'auto')
                
        # Patch for RandomForest estimators lacking 'monotonic_cst' in newer scikit-learn versions
        if hasattr(model, 'named_estimators_') and 'rf' in model.named_estimators_:
            rf_model = model.named_estimators_['rf']
            if hasattr(rf_model, 'estimators_'):
                for tree in rf_model.estimators_:
                    if not hasattr(tree, 'monotonic_cst'):
                        setattr(tree, 'monotonic_cst', None)
                
        le = joblib.load(models_dir / "label_encoder.joblib")
        extractor = VisionTransformerExtractor()
        base_model = model.named_estimators_['xgb']
        explainer = shap.TreeExplainer(base_model)
        image_paths = [p for p in list(data_dir.rglob("*.*")) if p.parent.name not in ["test", "10"]]
    except Exception as e:
        st.error(f"Error loading application assets: {e}")
        return None, None, None, None, None
        
    return model, le, extractor, explainer, image_paths

# --- Main App Interface ---
st.title("AI Medical Image Analyzer")
st.write("This tool uses a deep learning model to analyze medical images. Upload an image or use a random sample to get a prediction about the tissue type.")

with st.spinner("Loading AI models and image library... This may take up to a minute on the first run."):
    model, le, extractor, explainer, image_paths = load_assets()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Controls")
    uploaded_file = st.file_uploader("Upload Your Image", type=["png", "jpg", "jpeg"])
    if st.button("Use a Random Sample Image", use_container_width=True):
        if image_paths:
            st.session_state.image_to_process = random.choice(image_paths)
            if 'uploaded_file' in st.session_state: del st.session_state['uploaded_file']
        else:
            st.warning("No clean images found to test with.")

# --- Analysis Section ---
image_path = None
if uploaded_file:
    image_path = uploaded_file
    if 'image_to_process' in st.session_state: del st.session_state['image_to_process']
elif 'image_to_process' in st.session_state:
    image_path = st.session_state.image_to_process

if model and image_path:
    col1, col2 = st.columns([2, 3])
    
    try:
        image = Image.open(image_path)
        with col1:
            st.header("Image Preview")
            st.image(image, caption="Image for Analysis", use_container_width=True)

        with col2:
            st.header("AI Analysis")
            with st.spinner("Analyzing..."):
                # 1. Process Image
                temp_path = Path("temp_image.png")
                image.convert("RGB").save(temp_path)
                embedding = extractor.get_embedding(str(temp_path))
                embedding_reshaped = embedding.reshape(1, -1)
                
                # 2. Predict
                prediction_encoded = model.predict(embedding_reshaped)[0]
                prediction_proba = model.predict_proba(embedding_reshaped)
                predicted_class_technical = le.inverse_transform([prediction_encoded])[0]
                confidence = prediction_proba[0][prediction_encoded]
                
                # --- TRANSLATE TO USER-FRIENDLY LABEL ---
                display_class = LABEL_MAPPING.get(predicted_class_technical, predicted_class_technical.title())
                description_html = DESCRIPTION_MAPPING.get(predicted_class_technical, "<p>No detailed description available.</p>")
                
                st.success(f"**Prediction:** {display_class}")
                st.metric("Confidence", f"{confidence:.2%}")
                
                st.markdown(f'<div style="background: rgba(15, 23, 42, 0.6); backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px); border-radius: 16px; border: 1px solid rgba(255, 255, 255, 0.1); border-left: 4px solid #f43f5e; box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3); padding: 25px; margin-bottom: 25px; color: #f1f5f9; position: relative; overflow: hidden;"><div style="position: absolute; top: -50px; right: -50px; width: 100px; height: 100px; background: rgba(244, 63, 94, 0.2); filter: blur(40px); border-radius: 50%;"></div>{description_html}</div>', unsafe_allow_html=True)
                
                # 3. Explain (SHAP)
                st.subheader("Prediction Explanation")
                shap_explanation = explainer(embedding_reshaped)
                shap_values_for_class = shap_explanation.values[0, :, prediction_encoded]
                base_value_for_class = shap_explanation.base_values[0, prediction_encoded]
                
                force_plot = shap.force_plot(base_value_for_class, shap_values_for_class, embedding_reshaped[0], matplotlib=True, show=False, text_rotation=15)
                st.pyplot(force_plot, bbox_inches='tight', use_container_width=True)

                with st.expander("How to read this plot?"):
                    st.write("""
                    This plot shows the internal reasoning of the AI model.
                    - **Base Value:** The model's average prediction for this category.
                    - **Features in Red:** Abstract features learned from the image that **pushed the prediction higher** (confirming the result).
                    - **Features in Blue:** Abstract features that **pushed the prediction lower** (contradicting the result).
                    The final prediction is the sum of all these feature influences.
                    """)
                
                # 4. Show Full Probabilities with user-friendly names
                st.subheader("All Class Probabilities")
                proba_df = pd.DataFrame({'Technical Label': le.classes_, 'Probability': prediction_proba[0]})
                # --- TRANSLATE ALL LABELS IN THE TABLE ---
                proba_df['Class'] = proba_df['Technical Label'].map(LABEL_MAPPING)
                proba_df = proba_df[['Class', 'Probability']].sort_values('Probability', ascending=False)
                st.dataframe(proba_df, use_container_width=True)

                # --- GENERATE DETAILED HTML REPORT ---
                # Encode the original medical image to base64
                img_buffer = BytesIO()
                image.convert("RGB").save(img_buffer, format="PNG")
                img_b64 = base64.b64encode(img_buffer.getvalue()).decode()
                
                # Encode the matplotlib SHAP plot to base64
                shap_buffer = BytesIO()
                force_plot.savefig(shap_buffer, format="PNG", bbox_inches='tight')
                shap_b64 = base64.b64encode(shap_buffer.getvalue()).decode()
                
                # Format probability table for HTML
                proba_display_df = proba_df.copy()
                proba_display_df['Probability'] = proba_display_df['Probability'].apply(lambda x: f"{x:.2%}")
                html_table = proba_display_df.to_html(classes="report-table", index=False)
                
                html_report_content = f"""
                <!DOCTYPE html>
                <html>
                <head>
                    <meta charset="UTF-8">
                    <title>AI Medical Analysis Report - {display_class}</title>
                    <style>
                        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; color: #333; max-width: 900px; margin: 0 auto; padding: 40px; background-color: #fcfcfc; }}
                        .container {{ background-color: white; padding: 40px; border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.08); }}
                        h1 {{ color: #2c3e50; border-bottom: 2px solid #3b82f6; padding-bottom: 15px; margin-bottom: 30px; text-align: center; }}
                        h2, h3 {{ color: #1e40af; margin-top: 30px; }}
                        .header-logo {{ font-size: 24px; font-weight: bold; color: #3b82f6; text-align: center; margin-bottom: 20px; }}
                        .metric {{ background: linear-gradient(135deg, #eff6ff 0%, #dbecfe 100%); border-left: 5px solid #3b82f6; padding: 20px; margin: 30px 0; font-size: 1.25em; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }}
                        .metric strong {{ color: #1e3a8a; }}
                        .description {{ background: #f8fafc; padding: 25px; border-radius: 12px; margin-bottom: 40px; border: 1px solid #e2e8f0; }}
                        .image-container {{ text-align: center; margin: 40px 0; padding: 20px; background: #f8fafc; border-radius: 12px; border: 1px solid #e2e8f0; }}
                        .image-container img {{ max-width: 100%; max-height: 500px; border-radius: 8px; box-shadow: 0 8px 16px rgba(0,0,0,0.1); }}
                        .image-caption {{ margin-top: 15px; font-size: 0.9em; color: #64748b; font-style: italic; }}
                        .report-table {{ width: 100%; border-collapse: collapse; margin-top: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }}
                        .report-table th, .report-table td {{ border: 1px solid #e2e8f0; padding: 15px; text-align: left; }}
                        .report-table th {{ background-color: #f1f5f9; color: #334155; font-weight: 600; text-transform: uppercase; font-size: 0.85em; letter-spacing: 0.5px; }}
                        .report-table tr:nth-child(even) {{ background-color: #f8fafc; }}
                        .footer {{ margin-top: 60px; font-size: 0.85em; color: #64748b; text-align: center; border-top: 1px solid #e2e8f0; padding-top: 30px; }}
                        .warning {{ color: #b91c1c; font-weight: bold; }}
                    </style>
                </head>
                <body>
                    <div class="container">
                        <div class="header-logo">◈ AI Medical Diagnostic System</div>
                        <h1>Comprehensive Tissue Analysis Report</h1>
                        
                        <div class="metric">
                            <div><strong>Primary AI Finding:</strong> {display_class}</div>
                            <div style="margin-top: 10px;"><strong>Confidence Score:</strong> <span style="color: #059669;">{confidence:.2%}</span></div>
                        </div>
                        
                        <div class="description">
                            <h2>Clinical Assessment & Definition</h2>
                            {description_html}
                        </div>
                        
                        <h2>Scanned Medical Sample</h2>
                        <div class="image-container">
                            <img src="data:image/png;base64,{img_b64}" alt="Medical Sample Image" />
                            <div class="image-caption">Figure 1: Original medical scan provided for analysis.</div>
                        </div>
                        
                        <h2>AI Reasoning (SHAP Interpretation)</h2>
                        <p>The following plot visualizes the internal reasoning path of the gradient boosting model. Features (abstract patterns learned by the vision transformer) represented in <strong>red</strong> pushed the model's confidence higher to confirm the diagnosis, while features in <strong>blue</strong> contradicted it. The final prediction is the aggregate of all these influences.</p>
                        <div class="image-container" style="background: white;">
                            <img src="data:image/png;base64,{shap_b64}" alt="SHAP Plot" style="box-shadow: none;" />
                            <div class="image-caption">Figure 2: SHAP Feature Importance Force Plot.</div>
                        </div>
                        
                        <h2>Full Probability Distribution</h2>
                        <p>The AI model evaluates the image against all known tissue classes. Below is the full confidence distribution.</p>
                        {html_table}
                        
                        <div class="footer">
                            <span class="warning">⚠️ CONFIDENTIAL & EXPERIMENTAL ⚠️</span><br><br>
                            This AI Medical Image Analyzer report is generated via experimental machine learning pipelines for educational, research, and technical-demonstration purposes only. It is <strong>NOT</strong> a medical diagnosis. The tools and algorithms driving this report have not been evaluated or approved by the FDA or any medical authority. <strong>This document must not be used as a substitute for professional medical advice, clinical diagnosis, or treatment.</strong> Always consult a qualified healthcare provider regarding medical conditions.
                        </div>
                    </div>
                </body>
                </html>
                """
                
                st.download_button(
                    label="⬇️ Download Detailed Electronic HTML Report",
                    data=html_report_content,
                    file_name="Comprehensive_Medical_Report.html",
                    mime="text/html"
                )
                
                if temp_path.exists(): temp_path.unlink()
                if 'image_to_process' in st.session_state: del st.session_state['image_to_process']

    except Exception as e:
        st.error(f"An error occurred during analysis: {e}")

st.markdown("---")
st.warning("**Disclaimer:** This tool is for educational and research purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.", icon="⚠️")