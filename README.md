# Machine Learning Project

An end-to-end Machine Learning project covering three different data types: numerical, image, and text data. The project includes data preprocessing, feature extraction, model training, hyperparameter tuning, evaluation, model comparison, and an interactive Streamlit GUI.

## Project Overview

The project is divided into three main parts:

### Part A: Numerical Data – Insurance Cost Prediction

**Dataset:** Medical Insurance Cost

**Objective:** Predict individual medical insurance charges based on personal and demographic features.

**Models:**
- Linear Regression
- K-Nearest Neighbors (KNN) Regressor
- Voting Regressor (Ensemble – Bonus)

**Main Steps:**
- Exploratory Data Analysis (EDA).
- Handling missing values and categorical features.
- Encoding and feature scaling.
- Splitting the dataset into training, validation, and testing sets.
- Hyperparameter tuning for KNN.
- Model evaluation using MAE, RMSE, and R².
- Actual vs. Predicted visualization and model comparison.

### Part B: Image Data – Fruit Classification

**Dataset:** Fruits-360

**Objective:** Classify fruit images into five selected classes.

**Selected Classes:**
1. Apple Red 2
2. Pepper Red 4
3. Tomato Cherry Red 2
4. Pear 14
5. Grapefruit Pink 1

**Models:**
- Logistic Regression
- KNN Classifier
- K-Means Clustering

**Main Steps:**
- Image resizing to 100 × 100 pixels.
- Conversion to grayscale.
- HOG feature extraction.
- Feature scaling.
- PCA for dimensionality reduction where applicable.
- Training, validation, and testing.
- Hyperparameter tuning.
- Evaluation using Accuracy, Confusion Matrix, Precision, Recall, F1-score, and Silhouette Score for K-Means.
- Cluster-to-label mapping for K-Means.

**Dataset Download:**

The image dataset is not included in the repository. It is downloaded through KaggleHub in the image preprocessing notebook.

### Part C: Text Data – SMS Spam Classification

**Dataset:** SMS Spam Collection

**Objective:** Classify SMS messages as Spam or Ham.

**Models:**
- Logistic Regression
- Linear Support Vector Machine (SVM)
- Logistic Regression from Scratch (Bonus)

**Main Steps:**
- Text cleaning and normalization.
- Lowercasing.
- Removing HTML tags, URLs, numbers, punctuation, and stopwords.
- TF-IDF feature extraction.
- Training and validation using stratified cross-validation.
- Hyperparameter tuning.
- Evaluation using Accuracy, Confusion Matrix, Precision, Recall, and F1-score.
- Comparison between the classification models.

## Project Structure

```text
ML-Project/
│
├── gui/
│   └── app.py
│
├── models/
│   ├── LinearReg.pkl
│   ├── knn_regressor.pkl
│   ├── voting_regressor.pkl
│   ├── numerical_preprocessing.pkl
│   ├── logistic_regressionLast.joblib
│   ├── knnLast.joblib
│   ├── kmeansLast.joblib
│   ├── logistic_regression_text.pkl
│   ├── linear_svm.pkl
│   └── logistic_regression_text_scratch.pkl
│
├── part_a_numerical/
│   ├── data/
│   ├── 01_Numercal_PrePreprocessing.ipynb
│   ├── 02_LinearRegression.ipynb
│   ├── 03_knn_regressor.ipynb
│   ├── 04_comparison.ipynb
│   └── 05_ensemble.ipynb
│
├── part_b_images/
│   ├── data/
│   └── images__and_preprocessing_.ipynb
│
├── part_c_text/
│   ├── data/
│   ├── 01_cleaning_features.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_linear_svm.ipynb
│   ├── 04_logistic_regression_from_scratch.ipynb
│   ├── 05_comparison.ipynb
│   └── text_utils.py
│
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nour-ehab/ML-Project
cd ML-Project
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Notebooks

Open Jupyter Notebook:

```bash
jupyter notebook
```

Run the notebooks in the following order:

**Part A – Numerical**
1. `01_Numercal_PrePreprocessing.ipynb`
2. `02_LinearRegression.ipynb`
3. `03_knn_regressor.ipynb`
4. `04_comparison.ipynb`
5. `05_ensemble.ipynb`

**Part B – Images**
1. `images__and_preprocessing_.ipynb`

The image notebook downloads the Fruits-360 dataset using KaggleHub. Make sure the required dataset is accessible before running the notebook.

**Part C – Text**
1. `01_cleaning_features.ipynb`
2. `02_logistic_regression.ipynb`
3. `03_linear_svm.ipynb`
4. `04_logistic_regression_from_scratch.ipynb`
5. `05_comparison.ipynb`

## Running the GUI

The project provides an interactive GUI built with Streamlit.

To launch the application, run the following command from the project root directory:

```bash
streamlit run gui/app.py
```

The GUI provides three main prediction sections:

- **Numerical Prediction:** Enter insurance-related information to predict insurance charges.
- **Image Classification:** Upload a fruit image to classify it using Logistic Regression, KNN, or K-Means.
- **Text Classification:** Enter an SMS message to classify it as Spam or Ham using Logistic Regression or Linear SVM.

The GUI loads the previously saved models from the `models/` directory. It does not retrain the models during application execution.

## Saved Models

All trained models and preprocessing objects required by the GUI are stored in the `models/` directory.

These include:
- Numerical regression models and preprocessing pipeline.
- Image classification and clustering models.
- Text classification models.

The saved models allow predictions on new inputs without repeating the training process.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Scikit-image
- NLTK
- Pillow
- Joblib
- KaggleHub
- Streamlit
- Jupyter Notebook

## Reproducibility

Random states are specified in the data splitting and model training procedures to support reproducible experiments.

The same preprocessing steps and feature extraction procedures used during training are applied to new inputs in the GUI.

## Authors

Machine Learning Project Team

Faculty of Computers and Artificial Intelligence  
Capital University