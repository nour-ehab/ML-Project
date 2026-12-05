from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog

# ---------------------------------------------------------
# 1) Project paths
# ---------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = ROOT_DIR / "models"
PART_C_DIR = ROOT_DIR / "part_c_text"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if str(PART_C_DIR) not in sys.path:
    sys.path.insert(0, str(PART_C_DIR))


# ---------------------------------------------------------
# 2) Streamlit page setup + styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="ML Workspace",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>

    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    /* =========================================
    1. GLOBAL THEME
    ========================================= */

    :root {
        --dusty-rose: #D6A3AD;
        --burgundy: #641E32;
        --dark-burgundy: #4A1725;
        --muted-rose: #A1777F;
        --soft-pink: #E8C2C8;
        --light-pink: #F8EFF0;
        --white: #FFFFFF;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                circle at 8% 0%,
                rgba(100, 30, 50, .10),
                transparent 28%
            ),
            radial-gradient(
                circle at 92% 5%,
                rgba(232, 194, 200, .30),
                transparent 25%
            ),
            var(--dusty-rose);

        color: var(--burgundy);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stAppViewContainer"] {
        background: transparent;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }


    /* =========================================
    2. HERO HEADER
    ========================================= */

    .hero {
        padding: 28px 32px;
        border: 1px solid rgba(255,255,255,.15);
        border-radius: 24px;

        background: linear-gradient(
            120deg,
            var(--dark-burgundy),
            var(--burgundy)
        );

        box-shadow: 0 18px 55px rgba(74, 23, 37, .20);
        margin-bottom: 24px;
    }

    .eyebrow {
        color: var(--soft-pink);
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .hero h1 {
        color: var(--white);
        font-size: clamp(32px, 5vw, 48px);
        line-height: 1.08;
        margin: 8px 0 10px 0;
        font-weight: 800;
    }

    .hero p {
        color: var(--light-pink);
        font-size: 15px;
        margin: 0;
    }


    /* =========================================
    3. SECTION HEADINGS
    ========================================= */

    .section-title {
        color: var(--burgundy);
        font-size: 21px;
        font-weight: 800;
        margin: 12px 0 4px 0;
    }

    .muted {
        color: #69434D;
        font-size: 13px;
    }


    /* =========================================
    4. CARDS & CONTAINERS
    ========================================= */

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid rgba(100, 30, 50, .18);
        border-radius: 18px;
        background: rgba(248, 239, 240, .55);
    }

    div[data-testid="stForm"] {
        border: 1px solid rgba(100, 30, 50, .20);
        border-radius: 18px;
        padding: 18px;
        background: var(--soft-pink);
    }


    /* =========================================
    5. BUTTONS
    ========================================= */

    .stButton > button,
    .stFormSubmitButton > button {
        border: 1px solid var(--burgundy);
        border-radius: 12px;
        min-height: 46px;

        color: var(--white);
        font-weight: 800;
        font-color: var(--white);

        background: linear-gradient(
            90deg,
            var(--dark-burgundy),
            var(--burgundy)
        );

        transition: all .2s ease;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        border: 1px solid var(--dark-burgundy);
        color: var(--white);

        background: linear-gradient(
            90deg,
            var(--burgundy),
            var(--muted-rose)
        );

        filter: brightness(1.05);
        transform: translateY(-1px);
    }


    /* =========================================
    6. METRICS
    ========================================= */

    [data-testid="stMetric"] {
        background: var(--soft-pink);
        border: 1px solid rgba(100, 30, 50, .18);
        border-radius: 16px;
        padding: 14px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: var(--burgundy);
    }


    /* =========================================
    7. FILE UPLOADER
    ========================================= */

    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(100, 30, 50, .50);
        border-radius: 14px;
        padding: 10px;
        background: rgba(248, 239, 240, .55);
    }


    /* =========================================
    8. LABELS
    ========================================= */

    label,
    .stSelectbox label,
    .stNumberInput label,
    .stTextArea label {
        color: var(--burgundy) !important;
        font-weight: 600 !important;
    }


    /* =========================================
    9. PREDICTION RESULT
    ========================================= */

    .result-card {
        border: 1px solid rgba(232, 194, 200, .45);
        border-radius: 18px;
        padding: 20px 22px;

        background: linear-gradient(
            120deg,
            var(--dark-burgundy),
            var(--burgundy)
        );

        margin-top: 14px;
    }

    .result-label {
        color: var(--soft-pink);
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1.6px;
        text-transform: uppercase;
    }

    .result-value {
        color: var(--white);
        font-size: 30px;
        font-weight: 800;
        margin-top: 5px;
        overflow-wrap: anywhere;
    }


    /* =========================================
    10. INPUTS & SELECT BOXES
    ========================================= */

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {

        background-color: var(--dark-burgundy) !important;

        border: 1px solid rgba(255,255,255,.15) !important;

        border-radius: 10px;
    }

    div[data-baseweb="select"] *,
    div[data-baseweb="input"] *,
    div[data-baseweb="textarea"] * {
        color: var(--light-pink) !important;
    }

    /* Dropdown menu */

    [role="listbox"] {
        background: var(--dark-burgundy) !important;
    }

    [role="option"] {
        color: var(--light-pink) !important;
    }

    [role="option"]:hover {
        background: var(--burgundy) !important;
    }


    /* =========================================
    11. SIDEBAR
    ========================================= */

    [data-testid="stSidebar"] {

        background: linear-gradient(
            180deg,
            #A1777F,
            #85636A
        );

        border-right: 1px solid rgba(100, 30, 50, .20);
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 20px;
        padding: 8px 0;
    }

    .sidebar-logo {
        background: linear-gradient(
            135deg,
            var(--burgundy),
            var(--dark-burgundy)
        );

        width: 46px;
        height: 46px;
        border-radius: 13px;

        display: flex;
        align-items: center;
        justify-content: center;

        font-size: 18px;
        font-weight: 800;
        color: var(--white);
        flex-shrink: 0;
    }

    .sidebar-title {
        color: var(--white);
        font-size: 24px;
        font-weight: 800;
        line-height: 1.2;
    }

    .sidebar-subtitle {
        color: var(--light-pink);
        font-size: 12px;
        margin-top: 4px;
    }

    .sidebar-heading {
        color: var(--light-pink);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.7px;
        margin: 12px 0;
        text-transform: uppercase;
    }


    /* =========================================
    12. SIDEBAR TASK NAVIGATION
    ========================================= */

    [data-testid="stSidebar"] .st-key-task_navigation
    div[role="radiogroup"] {

        display: flex;
        flex-direction: column;
        gap: 12px;
    }

    [data-testid="stSidebar"] .st-key-task_navigation
    div[role="radiogroup"] > label {

        background: var(--dark-burgundy);

        border: 1px solid rgba(255,255,255,.12);

        border-radius: 15px;
        padding: 17px 14px;
        margin: 0;

        width: 100%;
        min-height: 85px;

        box-sizing: border-box;
        cursor: pointer;

        transition: all .2s ease;
    }

    [data-testid="stSidebar"] .st-key-task_navigation
    div[role="radiogroup"] > label:hover {

        background: var(--burgundy);
        border-color: var(--soft-pink);
    }

    [data-testid="stSidebar"] .st-key-task_navigation
    div[role="radiogroup"] > label:has(input:checked) {

        background: linear-gradient(
            120deg,
            var(--burgundy),
            var(--dark-burgundy)
        );

        border-color: var(--soft-pink);

        box-shadow: 0 4px 20px rgba(74, 23, 37, .25);
    }

    [data-testid="stSidebar"] .st-key-task_navigation
    div[role="radiogroup"] > label > div:first-child {
        display: none;
    }

    [data-testid="stSidebar"] .st-key-task_navigation
    [data-testid="stMarkdownContainer"] p {

        color: var(--white) !important;

        font-size: 15px;
        font-weight: 700;
        line-height: 1.7;
        margin: 0;
    }

    [data-testid="stSidebar"] .st-key-task_navigation
    [data-testid="stMarkdownContainer"] em {

        color: var(--soft-pink);

        font-size: 12px;
        font-weight: 400;
        font-style: normal;
    }


    /* =========================================
    13. SIDEBAR MODEL NAVIGATION
    ========================================= */

    [data-testid="stSidebar"] .st-key-model_navigation
    div[role="radiogroup"] {

        display: flex;
        flex-direction: column;
        gap: 7px;
    }

    [data-testid="stSidebar"] .st-key-model_navigation
    div[role="radiogroup"] > label {

        background: transparent;

        border: 1px solid transparent;

        border-radius: 10px;
        padding: 10px 8px;
        margin: 0;

        width: 100%;
        box-sizing: border-box;

        transition: all .2s ease;
    }

    [data-testid="stSidebar"] .st-key-model_navigation
    div[role="radiogroup"] > label:hover {

        background: rgba(74, 23, 37, .55);
    }

    [data-testid="stSidebar"] .st-key-model_navigation
    div[role="radiogroup"] > label:has(input:checked) {

        background: var(--burgundy);

        border-color: var(--soft-pink);
    }

    [data-testid="stSidebar"] .st-key-model_navigation
    [data-testid="stMarkdownContainer"] p {

        color: var(--light-pink) !important;

        font-size: 13px;
        font-weight: 500;
    }


    /* =========================================
    14. SIDEBAR FOOTER
    ========================================= */

    .sidebar-footer {

        color: var(--light-pink);

        font-size: 11px;
        text-align: center;
        letter-spacing: .5px;
        padding: 12px 0;
    }


    /* =========================================
    15. DIVIDERS & GENERAL TEXT
    ========================================= */

    hr {
        border-color: rgba(100, 30, 50, .25) !important;
    }

    .stApp p {
        color: var(--burgundy);
    }

    /* Keep text inside dark hero and result cards white */

    .hero p,
    .result-card .result-value {
        color: var(--white);
    }

    /* Success messages */

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* Scrollbar */

    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: var(--dusty-rose);
    }

    ::-webkit-scrollbar-thumb {
        background: var(--burgundy);
        border-radius: 10px;
    }
    

    /* =========================================
     INPUTS & BUTTONS
    ========================================= */

    /* Number inputs */
    div[data-baseweb="input"] > div {
        background-color: #854052 !important;
        border: 1px solid #A96D7D !important;
        border-radius: 10px;
    }

    /* Text inputs and text areas */
    div[data-baseweb="textarea"] > div {
        background-color: #854052 !important;
        border: 1px solid #A96D7D !important;
        border-radius: 10px;
    }

    /* Input text */
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* Select boxes */
    div[data-baseweb="select"] > div {
        background-color: #854052 !important;
        border: 1px solid #A96D7D !important;
    }

    div[data-baseweb="select"] * {
        color: #FFFFFF !important;
    }

    /* Predict button */
    .stButton > button,
    .stFormSubmitButton > button {
        background: linear-gradient(
            90deg,
            #641E32,
            #854052
        ) !important;

        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;

        font-size: 15px !important;
        font-weight: 800 !important;

        border: 1px solid #641E32 !important;
        border-radius: 12px;
        min-height: 48px;

        box-shadow: 0 4px 12px rgba(100, 30, 50, .15);
    }

    /* Button hover */
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #A1777F !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        border-color: #641E32 !important;
    }

    /* Number input +/- buttons */
    div[data-testid="stNumberInput"] button {
        background-color: #854052 !important;
        color: #FFFFFF !important;
    }

    /* Input focus */
    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="textarea"] > div:focus-within {
        border: 1px solid #641E32 !important;
        box-shadow: 0 0 0 2px rgba(100, 30, 50, .15);
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #E8C2C8 !important;
        border-color: #854052 !important;
    }

    /* Uploaded file name and text */
    [data-testid="stFileUploader"] * {
        color: #641E32;
    }


    /* =========================================
    SELECTBOX DROPDOWN 
    ========================================= */

    /* Dropdown menu background */
    div[data-baseweb="popover"] {
        background-color: #641E32 !important;
        border: 1px solid #A1777F !important;
        border-radius: 10px !important;
        overflow: hidden;
    }

    /* Dropdown list */
    div[data-baseweb="popover"] ul {
        background-color: #641E32 !important;
    }

    /* All dropdown options */
    div[data-baseweb="popover"] li {
        background-color: #641E32 !important;
        color: #FFFFFF !important;
        font-weight: 500 !important;
    }

    /* Hover on options */
    div[data-baseweb="popover"] li:hover {
        background-color: #854052 !important;
        color: #FFFFFF !important;
    }

    /* Selected option */
    div[data-baseweb="popover"] li[aria-selected="true"] {
        background-color: #854052 !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* Dropdown text */
    div[data-baseweb="popover"] li * {
        color: #FFFFFF !important;
    }

    /* Dropdown scrollbar */
    div[data-baseweb="popover"] ul::-webkit-scrollbar {
        width: 6px;
    }

    div[data-baseweb="popover"] ul::-webkit-scrollbar-thumb {
        background-color: #D6A3AD;
        border-radius: 10px;
    }



    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 3) Load saved models once and keep them in memory
# ---------------------------------------------------------
@st.cache_resource
def load_models():
    """Load the already-trained models. No fitting/training happens here."""
    models = {
        "linear_regression": joblib.load(MODELS_DIR / "LinearReg.pkl"),
        "knn_regressor": joblib.load(MODELS_DIR / "knn_regressor.pkl"),
        "voting_regressor": joblib.load(MODELS_DIR / "voting_regressor.pkl"),
        "numerical_preprocessing": joblib.load(
            MODELS_DIR / "numerical_preprocessing.pkl"
        ),
        "image_logistic": joblib.load(MODELS_DIR / "logistic_regressionLast.joblib"),
        "image_knn": joblib.load(MODELS_DIR / "knnLast.joblib"),
        "image_kmeans": joblib.load(MODELS_DIR / "kmeansLast.joblib"),
        "text_logistic": joblib.load(MODELS_DIR / "logistic_regression_text.pkl"),
        "text_svm": joblib.load(MODELS_DIR / "linear_svm.pkl"),
    }
    return models


try:
    MODELS = load_models()
except Exception as error:
    st.error(
        "I couldn't load the saved models. Check the models/ folder, file names, "
        "and the scikit-learn version used when the models were saved."
    )
    st.exception(error)
    st.stop()


# ---------------------------------------------------------
# 4) Small helper functions
# ---------------------------------------------------------
def prepare_numerical_input(age, sex, bmi, children, smoker, region):
    """
    Build one raw-data row, then apply the exact fitted preprocessing object.
    The preprocessing object handles imputation, scaling and one-hot encoding.
    """
    raw_row = pd.DataFrame(
        [{
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
        }]
    )

    preprocessing = MODELS["numerical_preprocessing"]
    transformed = preprocessing.transform(raw_row)

    # Keep the same feature order and names expected by the saved regressors.
    feature_names = [
        "age", "bmi", "children", "sex_male", "smoker_yes",
        "region_northeast", "region_northwest",
        "region_southeast", "region_southwest",
    ]
    return pd.DataFrame(transformed, columns=feature_names)


def extract_image_features(uploaded_image):
    """
    Reproduce the image notebook's preprocessing:
    RGB -> resize 100x100 -> grayscale -> HOG (128 features).
    The saved classifier pipelines apply StandardScaler internally.
    """
    uploaded_image.seek(0)

    image = Image.open(uploaded_image).convert("RGB")
    image = image.resize((100, 100))
    image_array = np.asarray(image)
    gray_image = rgb2gray(image_array)

    features = hog(
        gray_image,
        orientations=8,
        pixels_per_cell=(25, 25),
        cells_per_block=(1, 1),
        feature_vector=True,
    )

    if features.shape[0] != 128:
        raise ValueError(
            f"Expected 128 HOG features, but extracted {features.shape[0]}."
        )

    return image, features.reshape(1, -1)


def get_text_cleaner():
    """Import the same cleaning function used by the text notebook."""
    try:
        from text_utils import clean_text
        return clean_text
    except Exception as error:
        raise RuntimeError(
            "Couldn't import clean_text from text_utils.py. "
            "Keep text_utils.py in the project root and install/download NLTK stopwords."
        ) from error


def show_prediction(title, value, note=None):
    """Display a consistent result card."""
    note_html = f'<div class="muted">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">{title}</div>
            <div class="result-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# 5) Hero header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">💡ML Workspace</div>
        <h1>Machine Learning Platform</h1>
        <p>One workspace. Three ML tasks. Choose a model, provide your input,
        and get a prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 6) Choose the problem and model - Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">✨</div>
            <div>
                <div class="sidebar-title">ML Tasks and Models</div>
                <div class="sidebar-subtitle">ML Workspace</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">Select your task🎯</div>',
        unsafe_allow_html=True,
    )

    task_labels = {
        "Numerical · Insurance Cost": "📊**Numerical**  \n*Insurance Cost*",
        "Images · Fruits Classification": "🖼️**Images**  \n*Fruits Classification*",
        "Text · SMS Spam": "📝**Text**  \n*SMS Spam Detection*",
    }

    task = st.radio(
        "Problem type",
        [
            "Numerical · Insurance Cost",
            "Images · Fruits Classification",
            "Text · SMS Spam",
        ],
        format_func=lambda value: task_labels[value],
        label_visibility="collapsed",
        key="task_navigation",
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">Select an algorithm⚙️</div>',
        unsafe_allow_html=True,
    )

if task == "Numerical · Insurance Cost":
    model_options = {
        "Linear Regression": "linear_regression",
        "KNN Regressor": "knn_regressor",
        "Voting Regressor (Ensemble)": "voting_regressor",
    }
elif task == "Images · Fruits Classification":
    model_options = {
        "Logistic Regression": "image_logistic",
        "KNN Classifier": "image_knn",
        "K-Means (Clustering)": "image_kmeans",
    }
else:
    model_options = {
        "Logistic Regression": "text_logistic",
        "Linear SVM": "text_svm",
    }

with st.sidebar:
    if st.session_state.get("previous_task") != task:
        st.session_state["model_navigation"] = next(iter(model_options))
        st.session_state["previous_task"] = task

    selected_model_name = st.radio(
        "Select model",
        list(model_options.keys()),
        label_visibility="collapsed",
        key="model_navigation",
    )

    st.divider()

    st.markdown(
        """
        <div class="sidebar-footer">
            Machine Learning Project
        </div>
        """,
        unsafe_allow_html=True,
    )

selected_model_key = model_options[selected_model_name]

st.divider()


# ---------------------------------------------------------
# 7) Task-specific input + prediction
# ---------------------------------------------------------
if task == "Numerical · Insurance Cost":
    st.markdown('<div class="section-title">Enter insurance details</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Fill in the customer information to estimate insurance charges.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, value=25, step=1)
            sex = st.selectbox("Sex", ["female", "male"])
        with c2:
            bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=25.0, step=0.1)
            children = st.number_input("Number of children", min_value=0, max_value=10, value=0, step=1)
        with c3:
            smoker = st.selectbox("Smoker", ["no", "yes"])
            region = st.selectbox(
                "Region",
                ["northeast", "northwest", "southeast", "southwest"],
            )

        predict_clicked = st.button("Predict insurance cost", use_container_width=True)

    if predict_clicked:
        try:
            X_input = prepare_numerical_input(age, sex, bmi, children, smoker, region)
            prediction = float(
              np.asarray(MODELS[selected_model_key].predict(X_input)).reshape(-1)[0]
            )
            show_prediction(
                "Estimated insurance charges",
                f"${prediction:,.2f}",
                f"Model used: {selected_model_name}",
            )
        except Exception as error:
            st.error("Prediction failed. Check the numerical preprocessing/model files.")
            st.exception(error)


elif task == "Images · Fruits Classification":
    st.markdown('<div class="section-title">Upload a fruit image</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Upload an image. It will be resized and converted to HOG features '
        'using the same settings as the training notebook.</div>',
        unsafe_allow_html=True,
    )

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG and PNG.",
    )

    if uploaded_image is not None:
        preview_col, info_col = st.columns([1, 1], gap="large")
        with preview_col:
            st.image(uploaded_image, caption="Uploaded image", use_container_width=True)

        with info_col:
            st.markdown("**Image preprocessing**")
            st.write("• Convert to RGB")
            st.write("• Resize to 100 × 100")
            st.write("• Convert to grayscale")
            st.write("• Extract 128 HOG features")

        if st.button("Classify image", use_container_width=True):
            try:
                processed_image, X_image = extract_image_features(uploaded_image)
                if selected_model_key == "image_kmeans":
                    bundle = MODELS["image_kmeans"]
                    cluster_id = int(bundle["pipeline"].predict(X_image)[0])
                    class_index = int(bundle["cluster_to_label"][cluster_id])
                    if class_index < 0:
                        st.warning(
                            "This cluster did not have a mapped class in the training data."
                        )
                    else:
                        predicted_class = bundle["classes"][class_index]
                        show_prediction(
                            "Predicted fruit class",
                            predicted_class,
                            f"Model: K-Means · Cluster ID: {cluster_id}",
                        )
                else:
                    model = MODELS[selected_model_key]
                    predicted_index = int(model.predict(X_image)[0])
                    classes = MODELS["image_kmeans"]["classes"]
                    predicted_class = classes[predicted_index]
                    confidence_note = None

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(X_image)[0]
                        confidence_note = (
                            f"Model: {selected_model_name} · "
                            f"Confidence: {probabilities[predicted_index] * 100:.1f}%"
                        )
                    else:
                        confidence_note = f"Model: {selected_model_name}"

                    show_prediction(
                        "Predicted fruit class",
                        predicted_class,
                        confidence_note,
                    )
            except Exception as error:
                st.error("Image prediction failed. Check the image model files and dependencies.")
                st.exception(error)


else:
    st.markdown('<div class="section-title">Enter a message</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Type or paste an SMS message to classify it as spam or ham.</div>',
        unsafe_allow_html=True,
    )

    message = st.text_area(
        "Message text",
        height=170,
        placeholder="Example: Congratulations! You have won a free prize...",
    )

    if st.button("Classify message", use_container_width=True):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            try:
                clean_text = get_text_cleaner()
                cleaned_message = clean_text(message)

                if not cleaned_message:
                    st.warning("The message became empty after text cleaning. Try another message.")
                else:
                    model = MODELS[selected_model_key]
                    prediction = model.predict([cleaned_message])[0]
                    label = str(prediction).lower()

                    if label == "spam":
                        show_prediction(
                            "Message classification",
                            "🚨 SPAM",
                            f"Model used: {selected_model_name}",
                        )
                    else:
                        show_prediction(
                            "Message classification",
                            "✓ HAM · Not Spam",
                            f"Model used: {selected_model_name}",
                        )

                    with st.expander("View cleaned text"):
                        st.write(cleaned_message)
            except Exception as error:
                st.error("Text prediction failed. Check text_utils.py, NLTK stopwords, and model files.")
                st.exception(error)


# ---------------------------------------------------------
# 8) Footer
# ---------------------------------------------------------
st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#641E32; font-size:12px; padding:8px 0;">
        Machine Learning Platform · Predictions are generated using the team's saved models.
    </div>
    """,
    unsafe_allow_html=True,
)