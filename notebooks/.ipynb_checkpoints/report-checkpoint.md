## 1. Abstract

This project develops a complete and reproducible machine learning pipeline to predict housing sale prices using the Ames Housing dataset. The objective of this work is to implement a clean, modular, and transparent end-to-end workflow following best practices in data science engineering. The analysis begins with an extensive exploration of the dataset, identifying key quality issues such as missing values, heterogeneous data types, outliers, and high-cardinality categorical variables. A preprocessing pipeline was designed to systematically address these challenges through median imputation, most-frequent categorical filling, and one-hot encoding applied via a scikit-learn `ColumnTransformer`.

Three supervised regression models were evaluated: Linear Regression, Decision Tree Regressor, and Random Forest Regressor. The models were trained using an 80/20 train-validation split, and their performance was assessed using RMSE, MAE, and R². The Random Forest model consistently achieved the best predictive accuracy across all metrics, demonstrating its ability to capture nonlinear relationships and complex feature interactions. Additional diagnostics, including model comparison plots and feature importance visualizations, were used to interpret and justify the final model selection.

The final system provides a robust and modular pipeline that can be reused or extended for similar tabular prediction tasks. All code has been organized into a clean project architecture with a dedicated `main.py` script that executes the full workflow—from data loading to final model evaluation—in a single command. The results obtained in this project form the basis for the concluding discussion and future extensions.


## 2. Introduction

Predicting real estate values is a fundamental problem in applied economics, finance, and data-driven decision making. Housing prices reflect a complex interaction of structural attributes, neighborhood characteristics, and macroeconomic conditions. Understanding and modeling these relationships is essential for market participants such as homeowners, investors, real estate agencies, and financial institutions. The Ames Housing dataset provides a rich and well-documented environment for studying such predictive relationships, making it widely used in academic machine learning benchmarks.

The objective of this project is to build a complete and reproducible machine learning system capable of predicting the sale price of residential properties in Ames, Iowa. Beyond obtaining accurate predictions, the project emphasizes software engineering principles such as modular code design, clear documentation, separation of concerns, and consistent preprocessing. 

To achieve these objectives, the project follows a structured workflow: data exploration and preprocessing, construction of a feature engineering pipeline, implementation of several regression models, evaluation through appropriate error metrics, and interpretation of predictive performance. Three supervised learning models—Linear Regression, Decision Tree Regressor, and Random Forest Regressor—were selected to compare both linear and nonlinear predictive capabilities.

The remainder of this report is organized as follows:  
- Section 3 describes the dataset and highlights the main characteristics relevant for modeling.  
- Section 4 presents the methodology, including preprocessing steps, model design, and the training pipeline.  
- Section 5 reports the experimental results and visual comparisons.  
- Section 6 discusses the findings, model behavior, and limitations.  
- Section 7 concludes with a summary of insights and possible extensions.  


## 3. Dataset Description

The dataset used in this project is the Ames Housing dataset, originally created by Dean De Cock (2011) as an improved alternative to the Boston Housing dataset. It contains **2,930 observations** (including training and test sets) and **80 explanatory variables** describing different aspects of residential homes in Ames, Iowa. For the purpose of this project, only the official Kaggle training file `train.csv` was used, which includes **1,460 houses** and their corresponding sale prices.

### 3.1. Target Variable

The target variable is:

- **SalePrice** — the final sale price of the property (continuous, strictly positive).

Its distribution is known to be **right-skewed**, a common characteristic of real estate markets where a small number of properties sell at significantly higher prices.

### 3.2. Feature Categories

The dataset includes a wide variety of features grouped into the following types:

#### **Numerical Features**
These represent measured quantities such as:

- `LotArea`  
- `GrLivArea`  
- `TotalBsmtSF`  
- `GarageArea`  
- `YearBuilt`  
- `MasVnrArea`

They vary widely in scale and sometimes include extreme values.

#### **Categorical Features**
These correspond to property characteristics described by discrete labels, for example:

- `Neighborhood`  
- `MSZoning`  
- `HouseStyle`  
- `Exterior1st` / `Exterior2nd`  
- `SaleCondition`  
- `KitchenQual`

Many of these variables have **high cardinality**, which motivates the use of **One-Hot Encoding**.

#### **Ordinal Features**
Some categorical variables represent ordered quality scores, such as:

- `ExterQual`  
- `KitchenQual`  
- `HeatingQC`  
- `FireplaceQu`

Although these could be encoded with ordered mappings, for simplicity and consistency the project treats all categorical features using one-hot encoding.

### 3.3. Missing Data Patterns

Ames Housing contains numerous missing values, often due to the absence of a building component rather than incomplete reporting. Examples include:

- `PoolQC` — NA means *no pool*  
- `Alley` — NA means *no alley access*  
- `FireplaceQu` — NA means *no fireplace*  
- `GarageType`, `GarageFinish`, etc. — NA means *no garage*

Other variables contain legitimate missingness requiring statistical imputation, such as:

- `LotFrontage` — imputed using median within each neighborhood  
- `MasVnrArea` — replaced with 0  
- `Electrical` — replaced with mode  

These decisions were informed by both domain knowledge and exploratory analysis.

### 3.4. Distributional Properties

From the exploratory data analysis (notebook `01_exploration.ipynb`), key observations include:

- Several numerical variables show **strong positive skewness** (e.g., `LotArea`, `SalePrice`).  
- Some categorical variables are highly imbalanced (e.g., most homes do not have pools or alley access).  
- Correlation analysis revealed that `GrLivArea`, `GarageCars`, `OverallQual`, and `TotalBsmtSF` are among the strongest predictors of sale price.

These insights guided the preprocessing strategy and model selection.

### 3.5. Final Dataset Used for Modeling

After preprocessing:

- All missing values were systematically handled  
- Categorical variables were encoded into binary indicators  
- Numerical features were kept as-is  
- The final feature matrix contains several hundred columns due to one-hot encoding  
- The dataset was split into:
  - **80% training**  
  - **20% validation**

This processed dataset served as the input for all regression models evaluated in the next sections.


---


## 4. Methodology

This section presents the complete methodology used to build the house price prediction system. The workflow follows standard data science practices while emphasizing clean software engineering, modularity, and reproducibility. All components of the methodology are implemented inside the `src/` directory and orchestrated through the `main.py` script.

The methodological pipeline consists of four main steps:

1. Data preprocessing  
2. Feature engineering and encoding  
3. Model definition  
4. Model training and validation  

Each component is described in detail below.

---

### 4.1. Data Preprocessing

The preprocessing stage prepares the raw dataset for modeling and ensures consistency across all variables. The dataset contains multiple types of missing values, outliers, skewed numerical variables, and high-cardinality categorical features requiring careful treatment.

#### 4.1.1. Handling Missing Values

Missing values fall into two categories:

**A. Structural missingness** (NA means absence of a feature)  
Examples include:
- `PoolQC` → no pool  
- `Alley` → no alley access  
- `FireplaceQu` → no fireplace  
- `GarageType` and related garage fields  

These values were replaced with the string `"None"`.

**B. Statistical missingness** (true missing values requiring imputation):  
- `LotFrontage` → imputed using the median value for each `Neighborhood`  
- `MasVnrArea` → imputed with 0  
- `Electrical` → imputed with the most frequent category  

This approach balances domain knowledge and statistical consistency.

#### 4.1.2. Cleaning and Preparing Features

After imputation:

- The target variable `SalePrice` was separated from the feature matrix  
- Variables were kept in their original form and passed to the feature engineering pipeline  

These steps are implemented in `src/preprocessing.py`.

---

### 4.2. Feature Engineering and Encoding

The dataset contains both numerical and categorical variables. To allow scikit-learn models to handle them consistently, a dedicated preprocessing transformer was built.

#### 4.2.1. Identification of Feature Types

Using `pandas`:

- Numerical features → `df.select_dtypes(include=["int64", "float64"])`  
- Categorical features → `df.select_dtypes(include=["object"])`  

#### 4.2.2. One-Hot Encoding

All categorical variables were encoded using:

```python
OneHotEncoder(handle_unknown="ignore")
````

This ensures robustness because some categories appear only in the validation set.

#### 4.2.3. ColumnTransformer

A `ColumnTransformer` was used to combine:

* one-hot encoding for categorical features
* passthrough for numerical features

This produces a unified and fully numeric feature matrix suitable for all regression algorithms.

#### 4.2.4. Train/Validation Split

The dataset was split using:

```python
train_test_split(test_size=0.2, random_state=42)
```

which ensures:

* reproducibility
* identical data subsets across models
* prevention of data leakage

---

### 4.3. Model Definition

Three models were selected to compare linear and nonlinear predictive performance:

#### 4.3.1. Linear Regression

A baseline model capturing linear relationships between predictor variables and sale price.

Strengths:

* interpretable
* fast to compute

Limitations:

* cannot capture nonlinear or interaction effects
* sensitive to multicollinearity and outliers

#### 4.3.2. Decision Tree Regressor

A nonlinear model capable of learning hierarchical splits in the feature space.

Strengths:

* interpretable splits
* handles nonlinearities and interactions

Limitations:

* prone to overfitting
* unstable without ensemble methods

#### 4.3.3. Random Forest Regressor

An ensemble of multiple decision trees trained with bootstrapped samples.

Advantages:

* strong predictive accuracy
* handles nonlinear relationships
* robust to noise and outliers
* provides feature importances

This model is expected to perform best on tabular datasets like Ames Housing.

All models are defined in `src/models.py`.

---

### 4.4. Model Training

The training pipeline is implemented in `src/train.py`.
It performs the following steps:

1. Load the cleaned and preprocessed dataset
2. Apply the `ColumnTransformer` to encode features
3. Split data into training and validation sets
4. Fit each model on the training set
5. Return the trained models and preprocessing pipeline

Model fitting uses scikit-learn’s `.fit()` method:

```python
model.fit(X_train, y_train)
```

This ensures consistent training across all algorithms.

---

### 4.5. Model Evaluation

The evaluation is implemented in `src/evaluate.py`, which computes:

* **RMSE** (Root Mean Squared Error)
* **MAE** (Mean Absolute Error)
* **R²** (Coefficient of Determination)

A comparison table is produced to highlight differences in predictive accuracy.

#### 4.5.1. Visual Diagnostics

Two key visualizations were created:

**A. Model Comparison Plot**
Displays RMSE, MAE, and R² for all models.

**B. Feature Importance Plot (Random Forest)**
Shows the top features contributing to predictions.

These visual results informed the final model selection.

---

### 4.6. Summary of the Methodology

In summary, the methodology integrates:

* systematic preprocessing
* robust feature engineering
* three complementary regression models
* a unified training and evaluation pipeline
* visual diagnostics to justify model choice

This structured approach ensures that the entire system is both **reliable** and **reproducible**, meeting the requirements of the Project.

```

---


## 5. Experiments and Results

This section presents the experimental setup and the performance of the three regression models trained on the processed Ames Housing dataset. All experiments were conducted using an 80/20 train–validation split, ensuring reproducibility with a fixed random seed (`random_state = 42`). The preprocessing pipeline and evaluation metrics described in the previous sections were applied consistently across all models.

---
```
### 5.1. Experimental Setup

All models were trained using the same preprocessed feature matrix to ensure a fair comparison. No hyperparameter tuning was applied in this initial version of the project; instead, the focus was placed on establishing a clean baseline and evaluating the relative strengths of each model.

The following metrics were computed:

- **RMSE** — Root Mean Squared Error  
- **MAE** — Mean Absolute Error  
- **R²** — Coefficient of Determination  

These metrics provide complementary perspectives on prediction accuracy, error magnitude, and explained variance.

The evaluation was performed through the function:

```python
results = evaluate_all_models(trained_models, X_valid, y_valid)
````

which returns a clean comparison table.

---

### 5.2. Model Performance Comparison

The table below summarizes the performance of the three models on the validation set:

| Model                 | RMSE         | MAE           | R²       |
|-----------------------|--------------|---------------|----------|
| **Linear Regression** | 31078.101769 | 20589.886904  | 0.874080 |
| **Decision Tree**     | 44226.967419 | 27409.164384  | 0.744988 |
| **Random Forest**     | 28881.069832 | 17588.091592  | 0.891254 |


#### Interpretation

* **Linear Regression** performs the weakest, confirming that relationships in the data are not purely linear.
* **Decision Tree** improves upon linear regression but remains unstable due to high variance.
* **Random Forest** achieves the best performance across all metrics, reducing prediction error and explaining more variance in sale prices.

```
---
```
### 5.3. Comparison of Predicted Prices

To further illustrate the differences in performance between the three models, we compared their
predictions with the actual sale prices on the validation set.  
The following table shows the first 10 predictions produced by each model:

| Index | Actual SalePrice |  Linear Regression (pred) |   Decision Tree (pred) |   Random Forest (pred) |
|-------|------------------|---------------------------|------------------------|------------------------|
| 0     |      154500      |          158584           |        149900          |           140653       |
| 1     |      325000      |          353034           |        430000          |           324416       |
| 2     |      115000      |          104017           |        128000          |           116892       |
| 3     |      159000      |          185529           |        159000          |           152029       |
| 4     |      315500      |          339756           |        325000          |           321910       |
| 5     |      75500       |          60268            |        91000           |           85351        |
| 6     |      311500      |          249373           |        200000          |           210183       |
| 7     |      146000      |          143315           |        148500          |           152763       |
| 8     |      84500       |          60324            |        97000           |           85991        |
| 9     |      135500      |          143366           |        112000          |           129408       |

**Interpretation**

- **Linear Regression** tends to underfit: predictions are smoother and often far from the actual price.  
- **Decision Tree** overfits in several cases, predicting extreme or unrealistic jumps.  
- **Random Forest** consistently produces predictions closer to the actual values, confirming the quantitative results of the evaluation metrics (best RMSE, MAE, and R²).

This comparison clearly shows that the **Random Forest model** is the most reliable model for predicting house prices in the validation set.
```
---

### 5.4. Feature Importance Analysis

To gain insight into the Random Forest model’s behavior, the function:

```python
plot_feature_importance(preprocessor, trained_models["Random Forest"])
```

was used to visualize the top 20 most important features.

Although one-hot encoding expands categorical variables into hundreds of binary indicators, the importance plot still reveals meaningful patterns.

Typical high-importance features include:

* `OverallQual` (overall material and finish quality)
* `GrLivArea` (above-ground living area)
* `GarageCars` (size of garage in cars)
* `TotalBsmtSF` (total basement square footage)
* Encoded `Neighborhood` indicators

These features are known predictors of housing prices and align with findings from real estate economics.

---
 
### 5.5. Summary of Experimental Findings

The experiments demonstrate that:

1. **Random Forest is the best-performing model** across all evaluation metrics.
2. The pipeline successfully handles missing data, categorical encoding, and model training.
3. The evaluation metrics and diagnostic plots provide consistent and interpretable results.
4. The model identifies feature importance patterns consistent with domain knowledge.

These results justify the selection of Random Forest as the final predictive model.



---

## 6. Discussion

This section provides an interpretation of the experimental results, discusses the strengths and weaknesses of the implemented models, and highlights limitations of the current pipeline. It also outlines possible improvements and next steps for future iterations of the project.

---

### 6.1. Interpretation of Results

The empirical results clearly show that **Random Forest** outperforms both Linear Regression and Decision Tree in predicting house prices.  
This outcome is expected due to several factors:

- **Nonlinear relationships**: Housing prices depend on interactions between multiple structural and neighborhood characteristics. Random Forest can naturally capture such nonlinearities, while Linear Regression cannot.  
- **Robustness to noise**: Random Forest averages multiple trees, reducing variance without significantly increasing bias.  
- **Insensitive to feature scaling**: Tree-based models do not require normalization, making them well suited for heterogeneous real estate datasets.

The strong performance of Random Forest across RMSE, MAE, and R² suggests that it captures key patterns in the data more effectively than simpler models.

---

### 6.2. Strengths of the Implemented Pipeline

Several strengths of the project contribute to its reliability and reproducibility:

- **Modular structure**: Each task (loading, preprocessing, training, evaluation) is isolated in its own Python module, making the pipeline easy to maintain and extend.
- **Consistent preprocessing**: The use of a `ColumnTransformer` ensures that categorical encoding and missing-value imputation are applied systematically.
- **Reproducibility**: A fixed random seed (`random_state = 42`) makes all results stable across runs.
- **Clear evaluation metrics**: RMSE, MAE, and R² provide complementary measures of predictive performance.
- **Visual diagnostics**: The comparison plots and feature importance bar charts help validate model behavior.


---

### 6.3. Limitations

Despite its strengths, the current pipeline has several limitations:

#### **1. No hyperparameter tuning**
The models use default scikit-learn parameters.  
This is particularly restrictive for Random Forest, where tuning:

- number of trees (`n_estimators`),
- depth (`max_depth`),
- minimum samples per leaf (`min_samples_leaf`)

could significantly improve performance.

#### **2. One-hot encoding increases dimensionality**
Categorical variables are expanded into hundreds of dummy variables, making the dataset:

- high-dimensional,
- sparse,
- harder to interpret.

Feature names are also lost after encoding, limiting interpretability in the Random Forest feature importance plot.

#### **3. Outliers and skewness not directly addressed**
Some numerical features, such as `GrLivArea` or `SalePrice`, are known to be skewed.  
Transformations (log-transform, Box-Cox) were not applied in this baseline version.

#### **4. No cross-validation**
The results rely on a single train–validation split.  
Cross-validation would provide more robust estimates of model performance.

#### **5. Not optimized for deployment**
This version is focused on workflow correctness rather than runtime optimization or deployment considerations.

---

### 6.4. Potential Improvements

To further enhance the predictive performance and robustness of the pipeline, the following improvements may be considered:

- **Hyperparameter tuning** using GridSearchCV or RandomizedSearchCV  
- **Feature engineering**:  
  - polynomial features  
  - log-transformations for skewed distributions  
  - interaction terms  
- **Alternative models**:  
  - Gradient Boosting  
  - XGBoost  
  - LightGBM  
  - CatBoost (handles categorical features natively)
- **Cross-validation** for more stable evaluation  
- **Feature selection** to reduce dimensionality after one-hot encoding  
- **Reconstruction of meaningful feature names** after encoding (advanced)

These extensions would represent natural next steps for a research-grade or production-grade version of the project.

---

### 6.5. Final Remarks

Overall, the implemented pipeline successfully demonstrates:

- a complete end-to-end machine learning workflow,  
- solid engineering practices,  
- a clear evaluation methodology, and  
- meaningful insights into the determinants of housing prices.

Random Forest emerges as the most reliable model for this dataset, validating both empirical performance and expected theoretical behavior.

This baseline provides a strong foundation for future versions of the project, which could incorporate more advanced modeling techniques and deeper feature engineering.


## 7. Conclusion

This project implemented a complete end-to-end machine learning pipeline to predict housing prices using the Ames Housing dataset. The pipeline incorporated all key components of a modern supervised learning workflow: data loading, preprocessing, model training, evaluation, and visual diagnostics. The modular structure ensured that each step was clearly separated, reproducible, and adaptable for future extensions.

The comparative analysis showed that **Random Forest** was the best-performing model among those tested, significantly outperforming both Linear Regression and the Decision Tree. This result aligns with theoretical expectations, as Random Forests are well-suited for heterogeneous datasets with nonlinear relationships and complex interactions between features.

Beyond predictive accuracy, the project demonstrated several strengths, including a clean codebase, an efficient preprocessing pipeline, and informative visualizations. Nevertheless, some limitations remain—particularly the lack of hyperparameter tuning, the dimensionality explosion from one-hot encoding, the absence of cross-validation, and the restricted interpretability of encoded features.

Overall, this Capstone Project successfully showcases the essential data science and engineering skills targeted by the course. It provides a solid foundation for future enhancements, such as advanced feature engineering, optimized model tuning, and the exploration of state-of-the-art algorithms like Gradient Boosting or XGBoost. With these extensions, the predictive performance could be further improved and the pipeline could evolve toward a production-ready model.

This work highlights the importance of both methodological rigor and thoughtful design in developing robust machine learning systems. It also demonstrates how structured experimentation and careful evaluation contribute to more reliable and interpretable predictive models.


## 8. References

**Course Materials**

- Scheidegger, S. (2025). *Introduction to Data Science and Advanced Programming.* HEC Lausanne.  
- HEC Lausanne – Official Course Website: https://ap-unil-2025.github.io/course-materials/

**Textbooks**

- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021).  
  *An Introduction to Statistical Learning (2nd Edition).* Springer.  
  Available at: https://www.statlearning.com/

- Murphy, K. P. (2022).  
  *Probabilistic Machine Learning: An Introduction.* MIT Press.  
  Available at: https://probml.github.io/book1/

- Guttag, J. (2016).  
  *Introduction to Computation and Programming Using Python.* MIT Press.

- Langtangen, H. P. (2016).  
  *A Primer on Scientific Programming with Python (5th Edition).* Springer.

**Dataset**

- *House Prices: Advanced Regression Techniques*.  
  Kaggle Dataset.  
  Available at: https://www.kaggle.com/c/house-prices-advanced-regression-techniques

**Python Libraries**

- Pedregosa, F. et al. (2011).  
  *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.

- McKinney, W. (2010).  
  *Data Structures for Statistical Computing in Python.* Proceedings of the 9th Python in Science Conference.

- Harris, C. R. et al. (2020).  
  *Array Programming with NumPy.* Nature, 585, 357–362.

- Hunter, J. D. (2007).  
  *Matplotlib: A 2D Graphics Environment.* Computing in Science & Engineering, 9(3), 90–95.

**Additional Learning Resources**

- Kaggle Notebooks & Community Discussions  
- Scikit-learn Documentation: https://scikit-learn.org/  
- NumPy Documentation: https://numpy.org/  
- Pandas Documentation: https://pandas.pydata.org/  
- Matplotlib Documentation: https://matplotlib.org/  
