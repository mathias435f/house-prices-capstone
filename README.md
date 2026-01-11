
#  House Prices Prediction – Capstone Project (HEC Lausanne)

This repository contains a complete and fully functional machine learning pipeline designed to predict housing prices using the **Ames Housing Dataset** from Kaggle.

- clean, modular, and well-organized Python code  
- a reproducible end-to-end ML workflow  
- evaluation of multiple models  
- visual diagnostics and feature analysis  
- professional documentation and engineering best practices  

---

#  1. Project Overview

This project builds a **supervised machine learning regression pipeline** using three models:

- **Linear Regression**  
- **Decision Tree Regressor**  
- **Random Forest Regressor**

The pipeline automatically:

1. Loads the raw dataset  
2. Handles missing values  
3. Encodes categorical features  
4. Splits the dataset (train/validation)  
5. Trains multiple models  
6. Evaluates them using RMSE, MAE, R²  
7. Produces comparison visualizations  
8. Displays Random Forest feature importances  

###  Run the entire pipeline with:

```bash
python main.py
````

---

#  2. Project Structure

```text
Project/
├─ data/
│  └─ train.csv              # Input dataset
│
├─ notebooks/
│  └─ 01_exploration.ipynb   # EDA, visualizations, notes
│
├─ src/
│  ├─ data_loading.py        # Dataset loading
│  ├─ preprocessing.py       # Imputation & preprocessing
│  ├─ models.py              # Model definitions
│  ├─ train.py               # Training workflow
│  ├─ evaluate.py            # Metrics + visualization
│  └─ utils.py               # Optional helper tools
│
├─ tests/                    # (Optional) Unit tests
│
└─ main.py                   # Pipeline orchestrator
```

---

# 3. Dataset Description

* **Source:** Kaggle — *House Prices: Advanced Regression Techniques*
* **File used:** `data/train.csv`
* **Target variable:** `SalePrice`

### Key Feature Categories

#### Numerical Features

Examples: `GrLivArea`, `LotArea`, `YearBuilt`, `GarageArea`, etc.

#### Categorical Features

Examples: `Neighborhood`, `MSZoning`, `SaleType`, `HouseStyle`, etc.

### Main Challenges Addressed

* Missing values in both numeric & categorical fields
* High-cardinality categorical variables
* Outliers and skewness
* Mixed feature types
* Need for reproducible transformations

Full exploratory analysis is available in:

`notebooks/01_exploration.ipynb`

---

#  4. Methods and Pipeline

The entire workflow is implemented inside the `src/` directory following best software engineering practices.

---

## **4.1 Data Loading (`src/data_loading.py`)**

Responsible for loading the dataset:

```python
df = load_data()   # default path: ../data/train.csv
```

* Uses `pandas.read_csv`
* Ensures clean and consistent input for the preprocessing stage

---

## **4.2 Preprocessing (`src/preprocessing.py`)**

The preprocessing stage performs:

###  Missing value handling

* Numerical → imputed with **median**
* Categorical → imputed with **most frequent value**

###  Feature engineering

* Identifies numerical and categorical columns automatically

###  Encoding

* Uses `OneHotEncoder(handle_unknown="ignore")`
* Applied through `ColumnTransformer`

###  Train/validation split

Returns:

* `preprocessor` (fitted transformer)
* `X_train`, `X_valid`, `y_train`, `y_valid`

---

## **4.3 Model Definitions (`src/models.py`)**

Defines the three models used:

```python
{
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42)
}
```

These are returned in a dictionary for easy iteration.

---

## **4.4 Training Pipeline (`src/train.py`)**

Executes the training workflow:

1. Load dataset
2. Apply preprocessing (imputation, encoding)
3. Split into train/validation
4. Train all models with `.fit()`
5. Return trained models and data splits

Output format:

```python
{
    "preprocessor": ...,
    "Linear Regression": <trained model>,
    "Decision Tree": <trained model>,
    "Random Forest": <trained model>,
    "X_train": ...,
    "X_valid": ...,
    "y_train": ...,
    "y_valid": ...
}
```

---

## **4.5 Evaluation Pipeline (`src/evaluate.py`)**

The evaluation module provides:

---

### **a) evaluate_all_models()**

Computes:

* **RMSE**
* **MAE**
* **R²**

Returns a clean comparison table:

| Model             | RMSE | MAE | R²  |
| ----------------- | ---- | --- | --- |
| Linear Regression | ...  | ... | ... |
| Decision Tree     | ...  | ... | ... |
| Random Forest     | ...  | ... | ... |

---

### **b) plot_model_comparison()**

Creates 3 bar charts:

* RMSE comparison
* MAE comparison
* R² comparison

These charts help identify:

* best-performing model
* underfitting vs overfitting
* error magnitude differences

---

### **c) plot_feature_importance()**

Displays top-k important features (default: 20):

* Extracts `feature_importances_` from Random Forest
* Produces a horizontal bar chart
* Helps interpret which features matter most

---

#  5. Main Script (`main.py`)

This is the orchestrator of the entire project.

Running:

```bash
python main.py
```

Performs:

---

### **5.1 Load the dataset**

```python
df = load_data()
```

---

### **5.2 Preprocess the data**

```python
preprocessor, X_train, X_valid, y_train, y_valid = build_preprocessor(df)
```

---

### **5.3 Initialize the models**

```python
models = build_models()
```

---

### **5.4 Train all models**

```python
trained_models = train_models(models, preprocessor, X_train, y_train)
```

---

### **5.5 Evaluate the models**

```python
results = evaluate_all_models(trained_models, X_valid, y_valid)
```

---

### **5.6 Visualize diagnostics**

#### 1. Model Comparison Plot

```python
plot_model_comparison(results)
```

#### 2. Feature Importances (Random Forest)

```python
plot_feature_importance(preprocessor, trained_models["Random Forest"])
```

---

# 6. Final Notes & Project Status

This repository includes a fully functional machine learning system for housing price prediction using multiple models.

* All components of the pipeline work end-to-end.
* Random Forest consistently delivers the strongest performance.
* The notebook and visualizations support the technical report.
* The structure follows professional data science engineering standards.

###  To reproduce results:

```bash
cd Project
python main.py
```
---

# 7. Installation & Dependencies

This project requires **Python 3.8 or higher**.

All required dependencies are listed in the `requirements.txt` file.

To install them, run:

```bash
pip install -r requirements.txt

Main libraries used in this project include:

NumPy

Pandas

scikit-learn

Matplotlib

---
# 8. Reproducibility

Reproducibility was a key design objective of this project.

All stochastic components of the pipeline use a fixed random seed:

python
random_state = 42


This applies in particular to: 

train / validation splitting

Decision Tree and Random Forest model initialization

As a result, running the pipeline multiple times produces consistent and reproducible results.

---

# 9. AI Tools Usage (Required Appendix)

This project was developed and implemented entirely by myself.

Throughout the project, I primarily relied on my own work, the course material, and extensive trial-and-error
while coding and testing different components of the pipeline.

At several points, I discussed specific implementation issues with a close friend who is currently studying
Computer Science. These discussions were focused on low-level technical aspects of the code, such as:
- debugging Python errors related to module imports and file paths within a multi-folder project structure,
- identifying why certain preprocessing steps were failing due to unexpected data types or missing values,
- improving the robustness of the training pipeline by ensuring consistent inputs and outputs across functions.

In addition, I used an AI-based tool (ChatGPT) **once in a very limited way**, solely to help identify the cause
of a terminal execution issue related to running the main script from different working directories.
This assistance was strictly limited to debugging and did not involve writing or designing any part of the
project’s machine learning models or pipeline.

All preprocessing logic, model implementations, training workflows, evaluation procedures, and visualizations
were designed, coded, and validated by me. I fully understand every part of the submitted codebase.
# house-prices-capstone
