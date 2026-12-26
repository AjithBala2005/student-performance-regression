# Project Report: Student Performance Prediction (Decision Tree Regressor)

**Course Assignment:** Project 2 — Student Performance Prediction  
**Primary Model:** Decision Tree Regressor (Baseline, GridSearchCV-Tuned, and Cost-Complexity Pruned)  
**Comparison Models:** Linear Regression, Random Forest Regressor  
**Dataset Source:** [UCI Machine Learning Repository — Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)  
**Implementation Notebook:** [`Student_Performance_Prediction.ipynb`](Student_Performance_Prediction.ipynb)

---

## Introduction

Predicting academic outcomes early allows educators to identify at-risk students and provide timely academic support. This project applies supervised machine learning regression techniques to forecast students' final Mathematics examination scores (`G3`, integer scale `0–20`) using demographic, family, behavioral, attendance, and prior academic performance attributes.

In accordance with the project focus, the **Decision Tree Regressor** serves as the primary model—examined across an unpruned baseline, a cross-validated hyperparameter-tuned tree (`GridSearchCV`), and a cost-complexity pruned tree (`ccp_alpha`). To satisfy the assignment guideline of implementing and comparing at least three machine learning algorithms, **Linear Regression** and **Random Forest Regressor** are implemented and evaluated on identical data splits and cross-validation folds.

---

## Problem Statement

Build a regression model to predict students' final examination scores (`G3`, scale `0–20`) using factors such as weekly study time, attendance (`absences`), previous period grades (`G1`, `G2`), past class failures, family background, and other academic information. Evaluate and compare the predictive accuracy, generalization behavior, and interpretability of **Decision Tree Regressor** alongside **Linear Regression** and **Random Forest Regressor**.

---

## Dataset Description

The UCI Student Performance archive (`student.zip`) provides two semicolon-separated CSV files:
- **`data/student-mat.csv`** (Mathematics course): **395 students**, **33 attributes**
- **`data/student-por.csv`** (Portuguese language course): **649 students**, **33 attributes**

As documented in `data/student.txt`, **382 students appear in both files** (sharing identical student/family attributes). Directly merging both datasets without group-aware deduplication would duplicate student profiles across training and testing splits. Therefore, **`student-mat.csv`** is selected as the primary modeling dataset.

| Category | Count | Columns |
|---|---:|---|
| Numeric features | 15 | `age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`, `G1`, `G2` |
| Categorical features | 17 | `school`, `sex`, `address`, `famsize`, `Pstatus`, `Mjob`, `Fjob`, `reason`, `guardian`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic` |
| Target variable | 1 | `G3` — Final Mathematics grade (`0–20`) |

**Target Summary (`G3`):** Mean = `10.42`, Std = `4.58`, Median = `11.0`, Min = `0`, Max = `20`. Using Portugal's passing threshold (`G3 >= 10`), **67.1% (265 / 395)** of students passed and **32.9% (130 / 395)** failed.

---

## Data Preprocessing

All data quality checks were executed systematically inside Step 2 of the notebook:

1. **Missing Values:** `0` missing values across all 395 rows and 33 columns.
2. **Duplicate Records:** `0` duplicate rows.
3. **Categorical Consistency:** All 17 categorical columns contained clean, expected labels with no leading/trailing whitespace.
4. **Numeric Range Validation:** All 16 numeric columns (including `G3`) fell strictly within the valid ranges documented in `data/student.txt`.
5. **Zero Final Grades (`G3 == 0`):** `38` students (**9.6%**) recorded `G3 == 0` (`25` with `G2 > 0` and `13` with `G2 == 0`). Notably, **all `38 / 38` students with `G3 == 0` also have `absences == 0`**, strongly indicating students who withdrew or did not sit the final exam rather than ordinary low-attendance scores. These rows were **retained** to match the real UCI benchmark.
6. **Outliers (`absences`):** `15` records exceeded the IQR upper fence of `20.0` (max = `75`). They were retained because they are valid attendance counts and tree-based models handle skewed/extreme numeric values naturally.
7. **Leak-Free Pipeline Encoding & Scaling:**
   - **Tree Models (Decision Tree, Random Forest):** `ColumnTransformer` passing numeric columns through unchanged and encoding categorical columns with `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)`.
   - **Linear Regression:** `ColumnTransformer` applying `StandardScaler()` to numeric features and `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)` to categorical features.
   - All transformers are wrapped inside scikit-learn `Pipeline` objects and fitted **exclusively on the training split** (`316` rows).

**Train/Test Split (80/20, `random_state=42`):**
- Training set: `(316, 32)` | `G3` mean = `10.33`, std = `4.59`
- Testing set: `(79, 32)` | `G3` mean = `10.77`, std = `4.56`

---

## Exploratory Data Analysis (EDA)

### Numeric Correlations with Final Grade (`G3`)

| Feature | Pearson `r` with `G3` | Feature | Pearson `r` with `G3` |
|---|---:|---|---:|
| `G2` (2nd period grade) | **+0.9049** | `freetime` | +0.0113 |
| `G1` (1st period grade) | **+0.8015** | `Walc` (weekend alcohol) | -0.0519 |
| `Medu` (mother's education) | +0.2171 | `Dalc` (workday alcohol) | -0.0547 |
| `Fedu` (father's education) | +0.1525 | `health` | -0.0613 |
| `studytime` | +0.0978 | `traveltime` | -0.1171 |
| `famrel` | +0.0514 | `goout` | -0.1328 |
| `absences` | +0.0342 | `age` | -0.1616 |
| | | `failures` (past failures) | **-0.3604** |

### Group-Wise Final Grade Patterns

- **Past Failures (`failures`):** Strongest negative behavioral signal — mean `G3` drops from **`11.25`** (0 failures, *n*=312) to **`8.12`** (1 failure, *n*=50), **`6.24`** (2 failures, *n*=17), and **`5.69`** (3 failures, *n*=16).
- **Higher Education Aspiration (`higher`):** Students wanting higher education (*n*=375) average **`10.61`** vs **`6.80`** for those who do not (*n*=20).
- **Weekly Study Time (`studytime`):** Mean `G3` rises from **`10.05`** (`<2h`) and **`10.17`** (`2–5h`) to **`11.40`** (`5–10h`) and **`11.26`** (`>10h`).
- **Mother's Education (`Medu`):** Higher education (`Medu=4`, *n*=131) averages **`11.76`** vs **`8.68`** for primary education (`Medu=1`, *n*=59). *(Note: `Medu=0` has only n=3 students.)*
- **Internet & Address:** Home internet access averages **`10.62`** vs **`9.41`**; urban students average **`10.67`** vs **`9.51`** rural.
- **School & Sex:** `GP` averages **`10.49`** vs `MS` **`9.85`**; male students average **`10.91`** vs female **`9.97`**.
- **Extra School Support (`schoolsup`):** Students receiving extra support average lower (`9.43` vs `10.56`), reflecting targeted remediation for students already struggling.

---

## Data Visualisation

All charts were produced with **Matplotlib** and **Seaborn** and saved in `figures/`:

1. **Grade Distributions (`figures/01_g3_distribution.png`):** Highlights the bell-shaped core of `G3` around `10–11` alongside the sharp spike of `38` zero scores, and compares `G1` (mean `10.91`), `G2` (mean `10.71`), and `G3` (mean `10.42`).
   ![Distribution of Final Grade and Period Grades](figures/01_g3_distribution.png)

2. **Correlation Heatmap (`figures/02_correlation_heatmap.png`):** Confirms strong collinearity among `G1`, `G2`, and `G3`, parental education (`Medu`–`Fedu` `r = 0.62`), and alcohol consumption (`Dalc`–`Walc` `r = 0.65`).
   ![Correlation Heatmap](figures/02_correlation_heatmap.png)

3. **Key Factors vs. `G3` (`figures/03_categorical_eda.png`):** Compares `G3` distributions across weekly study time, past failures, higher education aspiration, and mother's education.
   ![Categorical EDA Boxplots](figures/03_categorical_eda.png)

4. **Prior Grades & Absences vs. `G3` (`figures/04_absences_and_prev_grades.png`):** Shows near-linear `G1`/`G2` relationships with `G3`—and visually reveals that **all `G3 == 0` points cluster directly at `absences == 0`**.
   ![Absences and Previous Grades vs G3](figures/04_absences_and_prev_grades.png)

5. **Decision Tree Depth Tuning (`figures/05_decision_tree_depth_tuning.png`):** Illustrates the bias–variance tradeoff: training `R²` hits `1.000` by depth `11`, whereas 5-fold CV `R²` peaks at **`max_depth = 5`** (`0.8550`) and degrades at deeper trees due to overfitting.
   ![Decision Tree Depth Tuning](figures/05_decision_tree_depth_tuning.png)

6. **Tuned Decision Tree Structure (`figures/06_decision_tree_structure.png`):** Top 3 levels of the tuned `max_depth=5` Decision Tree (26 leaves total), showing `G2 <= 10.5` as the root split and `absences <= 1.0` as the crucial left-branch split capturing zero-score cases.
   ![Decision Tree Structure](figures/06_decision_tree_structure.png)

7. **Feature Importances (`figures/07_feature_importance_dtr.png`):** Side-by-side comparison showing `G2` (`0.7833`) and `absences` (`0.1638`) dominating with prior grades, versus `absences` (`0.4852`), `failures` (`0.4406`), and `health` (`0.0742`) without `G1`/`G2`.
   ![Decision Tree Feature Importances](figures/07_feature_importance_dtr.png)

8. **Model Performance Comparison (`figures/08_model_comparison.png`):** Visual comparison of Test `R²`, RMSE, and MAE across all implemented models.
   ![Model Comparison](figures/08_model_comparison.png)

9. **Actual vs. Predicted & Residual Analysis (`figures/09_actual_vs_predicted_residuals.png`):** Shows tight predictions for typical grades and highlights the discrete large errors tied to `G3 == 0` and `absences == 0` records.
   ![Actual vs Predicted and Residuals](figures/09_actual_vs_predicted_residuals.png)

---

## Model Implementation

All models were trained on the exact same 316-row training split and tuned strictly via **5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`)** so the 79-row test set remained completely unseen.

### Primary Model: Decision Tree Regressor
1. **Baseline (`DecisionTreeRegressor(random_state=42)`):** Unconstrained tree grew to **depth `11` with `127` leaves**, memorizing the training set (`Train R² = 1.0000`).
2. **Hyperparameter-Tuned (`GridSearchCV`):** Searched `criterion` (`squared_error`, `absolute_error`), `max_depth` (`2–10, None`), `min_samples_split` (`2, 5, 10, 15`), and `min_samples_leaf` (`1, 2, 4, 6`).
   - **Best Parameters:** `criterion='squared_error'`, `max_depth=5`, `min_samples_leaf=2`, `min_samples_split=10`
   - **Tree Size:** Depth **`5`**, **`26` leaves** (saved as `models/decision_tree_regressor.joblib`)
   - **5-Fold CV `R²`:** **`0.8709`** (vs `0.8033` baseline — a **`+0.0675`** gain)
3. **Cost-Complexity Pruned (`ccp_alpha`):** Swept 30 pruning alphas derived from `cost_complexity_pruning_path`.
   - **Best `ccp_alpha`:** `0.0270` (depth **`7`**, **`21` leaves**, 5-fold CV `R²` = **`0.8460`**)

### Comparison Algorithms
4. **Linear Regression:** Ordinary least squares on standardized numeric + one-hot encoded categorical features.
5. **Random Forest Regressor (Tuned via `GridSearchCV`):** Ensemble of trees tuned over `n_estimators`, `max_depth`, `min_samples_leaf`, and `max_features`.
   - **Best Parameters:** `n_estimators=200`, `max_depth=None`, `max_features=0.7`, `min_samples_leaf=1`
   - **5-Fold CV `R²`:** **`0.8970`**

### Ablation Study (Without `G1` & `G2`)
All three algorithms were also re-trained and evaluated after dropping `G1` and `G2` to measure early-semester prediction capability from behavioral, demographic, and past-failure features alone.

---

## Results

### Main Model Performance Comparison (All Features, Including `G1` & `G2`)

*Saved to `model_comparison.csv` (sorted by Test `R²`):*

| Model | Train R² | CV R² (Mean ± Std) | CV RMSE | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest Regressor (Tuned)** | 0.9850 | **0.8970 ± 0.0316** | **1.4459** | 1.1608 | **3.7161** | **1.9277** | **0.8188** |
| **Decision Tree Regressor (Pruned)** | 0.9732 | 0.8460 ± 0.0631 | 1.7582 | **1.1150** | 3.9111 | 1.9777 | 0.8093 |
| **Decision Tree Regressor (Baseline)** | 1.0000 | 0.8033 ± 0.0533 | 2.0036 | 1.1392 | 4.2025 | 2.0500 | 0.7950 |
| **Linear Regression** | 0.8656 | 0.8039 ± 0.0317 | 1.9869 | 1.6467 | 5.6566 | 2.3784 | 0.7241 |
| **Decision Tree Regressor (Tuned)** | 0.9425 | **0.8709 ± 0.0437** | **1.6314** | 1.4114 | 6.0537 | 2.4604 | 0.7048 |

### Ablation Comparison (Without `G1` & `G2`)

*Saved to `model_comparison_no_g1g2.csv`:*

| Model | Train R² | CV R² (Mean ± Std) | CV RMSE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest Regressor (Tuned, No G1/G2)** | 0.6796 | **0.1989 ± 0.1465** | **3.9550** | **3.1090** | **3.8873** | **0.2631** |
| **Linear Regression (No G1/G2)** | 0.2888 | -0.0924 ± 0.2233 | 4.6070 | 3.3953 | 4.1957 | 0.1415 |
| **Decision Tree Regressor (Tuned, No G1/G2)** | 0.2890 | 0.1549 ± 0.1438 | 4.0636 | 3.4502 | 4.3865 | 0.0616 |

*(Best Decision Tree params without `G1`/`G2`: `max_depth=2`, `min_samples_leaf=2`, `min_samples_split=2`.)*

### Residual & Error Analysis (Key Insight)
The 5 largest prediction errors on the 79-student test set for the primary Tuned Decision Tree Regressor (`max_depth=5`) were:

| Test Row | `G1` | `G2` | `absences` | `failures` | Actual `G3` | DT Predicted | DT Error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 7 | 9 | **0** | 0 | **0** | 9.70 | -9.70 |
| 45 | 11 | 10 | **0** | 0 | 10 | 1.57 | +8.43 |
| 34 | 7 | 7 | **0** | 0 | 8 | 0.00 | +8.00 |
| 16 | 8 | 7 | **0** | 0 | 8 | 0.00 | +8.00 |
| 8 | 8 | 8 | **0** | 0 | **0** | 6.67 | -6.67 |

Every single one of the top 5 errors occurred on students with **`absences == 0`**. Because **all `38 / 38` students with `G3 == 0` in the dataset have `absences == 0`**, the `max_depth=5` tree learned a prominent early split on `absences <= 1.0`. While this substantially boosted **5-fold cross-validation `R²` (`0.8709` vs `0.8033` baseline)**, a handful of borderline `absences == 0` students in the small 79-row test split crossed into the opposite leaf—explaining why the depth-5 tree scored lower on that single test split (`0.7048`) than the pruned (`0.8093`) and baseline (`0.7950`) trees.

---

## Conclusion

This project successfully implemented **Student Performance Prediction** using **Decision Tree Regressor** as the primary model, evaluated against **Linear Regression** and **Random Forest Regressor** on the UCI Student Performance Mathematics dataset (`student-mat.csv`):

1. **Cross-Validated Accuracy & Interpretability:** On 5-fold cross-validation, **Random Forest Regressor** achieved the strongest overall performance (`CV R² = 0.8970`, `Test R² = 0.8188`, `Test RMSE = 1.9277`), followed closely by the **GridSearchCV-Tuned Decision Tree Regressor** (`CV R² = 0.8709`, `CV RMSE = 1.6314`)—which improved upon the unpruned baseline tree (`CV R² = 0.8033`) while producing an interpretable 5-level rule tree. The **Cost-Complexity Pruned Decision Tree** (`ccp_alpha = 0.0270`) achieved the **lowest Test MAE (`1.1150` grade points)** and `Test R² = 0.8093`.
2. **Primary Predictive Drivers:** Previous period grades—especially **`G2`** (`r = 0.9049`, tree importance `0.7833`)—dominate final grade prediction. Without `G1` and `G2`, all three models drop sharply in `R²` (`0.06–0.26`), with **`absences`**, **`failures`**, and **`health`** becoming the primary Decision Tree splits.
3. **Single-Tree Sensitivity to Zero Scores:** Because all 38 `G3 == 0` dropout/absent cases share `absences == 0`, single trees exhibit noticeable variance across small test splits (`N_test = 79`).
4. **Recommended Next Steps:**
   - Adopt a **two-stage model**: a binary classifier predicting `G3 == 0` (exam non-completion) followed by regression predicting `G3` for students who completed the exam (`G3 > 0`).
   - Incorporate `student-por.csv` using group-aware cross-validation (`GroupKFold`) to prevent overlapping-student leakage while expanding sample size.
   - Explore engineered features such as grade trend (`G2 - G1`), average parental education (`(Medu + Fedu) / 2`), and combined alcohol index (`Dalc + Walc`).
