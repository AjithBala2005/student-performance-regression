"""Build the Student Performance Prediction Jupyter notebook (Decision Tree Regressor focus)."""

import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12",
    },
}

cells = []

# Title & Overview
cells.append(md(
    """# Project 2: Student Performance Prediction (Decision Tree Regressor)

**Problem Statement:**  
Build a regression model to predict students' final examination scores (`G3`, scale 0–20) using factors such as study time, attendance (`absences`), previous period grades (`G1`, `G2`), family background, and other academic/behavioral information.

**Primary Algorithm:** Decision Tree Regressor (baseline, hyperparameter-tuned via `GridSearchCV`, and cost-complexity pruned)  
**Comparison Algorithms:** Linear Regression and Random Forest Regressor *(included to satisfy the project guideline of implementing and comparing at least three ML algorithms)*

**Dataset:** UCI Student Performance Dataset (`student-mat.csv`, Mathematics course)  
**Dataset Source Link:** https://archive.ics.uci.edu/dataset/320/student+performance

---

### Notebook Structure (Following Assignment Guidelines)
- **Step 1:** Dataset Understanding
- **Step 2:** Data Cleaning & Preprocessing
- **Step 3:** Exploratory Data Analysis (EDA)
- **Step 4:** Data Visualisation
- **Step 5:** Training & Testing
- **Step 6:** Model Implementation *(Decision Tree Regressor primary + Linear Regression & Random Forest Regressor + Ablation without G1/G2)*
- **Step 7:** Model Evaluation & Comparison
- **Step 8:** Final Observations & Conclusion"""
))

# Imports & setup
cells.append(code(
    """import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150

RANDOM_STATE = 42
os.makedirs("figures", exist_ok=True)
os.makedirs("models", exist_ok=True)

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 140)
print("Libraries loaded successfully.")"""
))

# STEP 1
cells.append(md(
    """---
## Step 1: Dataset Understanding

The UCI Student Performance archive (`student.zip`) contains two semicolon-separated CSV files:
- `data/student-mat.csv` — Mathematics course (**395 students**, 33 attributes)
- `data/student-por.csv` — Portuguese language course (**649 students**, 33 attributes)

As noted in `data/student.txt`, **382 students appear in both files** (matching on demographic/family attributes). Directly concatenating both files without care would duplicate student profiles across train/test splits and cause subtle leakage. Therefore, we use **`student-mat.csv`** as our primary benchmark dataset (zero duplicate records and wider grade variance) and briefly inspect `student-por.csv` for context."""
))

cells.append(code(
    """mat_df = pd.read_csv("data/student-mat.csv", sep=";")
por_df = pd.read_csv("data/student-por.csv", sep=";")

print(f"Mathematics dataset (student-mat.csv) shape: {mat_df.shape}")
print(f"Portuguese dataset  (student-por.csv) shape: {por_df.shape}")

df = mat_df.copy()
print("\\nColumns (33 total):")
print(list(df.columns))

print("\\nFirst 5 rows:")
display(df.head())"""
))

cells.append(code(
    """print("Dataset Info:")
df.info()

num_cols_all = df.select_dtypes(include="number").columns.tolist()
cat_cols_all = df.select_dtypes(exclude="number").columns.tolist()
print(f"\\nNumeric columns ({len(num_cols_all)}): {num_cols_all}")
print(f"Categorical columns ({len(cat_cols_all)}): {cat_cols_all}")
print(f"\\nTarget variable: G3 (Final grade, integer scale 0 to 20)")
print(df["G3"].describe())"""
))

# STEP 2
cells.append(md(
    """---
## Step 2: Data Cleaning & Preprocessing

Here we inspect data quality:
1. Missing values (`NaN`)
2. Duplicate rows
3. Inconsistent categorical entries (extra whitespace, unexpected labels)
4. Numeric range validation against the official attribute specification in `data/student.txt`
5. Outliers in `absences` and zero values in `G3`

**Important preprocessing design:** Encoding (`OneHotEncoder`) and scaling (`StandardScaler` for Linear Regression) are placed **inside scikit-learn `Pipeline` / `ColumnTransformer` objects** and fitted *only* on the training set (in Step 5–6) so there is zero data leakage into validation or test sets."""
))

cells.append(code(
    """# 1. Missing values
missing_total = int(df.isna().sum().sum())
print(f"Total missing values: {missing_total}")

# 2. Duplicate rows
dup_total = int(df.duplicated().sum())
print(f"Total duplicate rows: {dup_total}")

# 3. Check categorical values for inconsistencies / whitespace
print("\\nCategorical unique values check:")
for col in cat_cols_all:
    vals = sorted(df[col].unique().tolist())
    has_ws = any(isinstance(v, str) and v != v.strip() for v in vals)
    print(f"  {col:12s}: {vals}" + ("  [WHITESPACE FOUND]" if has_ws else ""))

# 4. Numeric range checks against student.txt specification
range_checks = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4),
    "traveltime": (1, 4), "studytime": (1, 4), "failures": (0, 4),
    "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5),
    "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "absences": (0, 93), "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}
print("\\nNumeric range validation:")
out_of_range = 0
for col, (lo, hi) in range_checks.items():
    mn, mx = int(df[col].min()), int(df[col].max())
    ok = (mn >= lo) and (mx <= hi)
    if not ok:
        out_of_range += 1
        print(f"  [OUT OF RANGE] {col}: min={mn}, max={mx} (expected [{lo}, {hi}])")
print(f"Columns out of expected range: {out_of_range}")"""
))

cells.append(code(
    """# 5. Inspect zero G3 scores and high-absence outliers
zero_g3 = df[df["G3"] == 0]
print(f"Students with G3 == 0: {len(zero_g3)} ({len(zero_g3)/len(df)*100:.1f}%)")
print("Sample of students with G3 == 0:")
display(zero_g3[["age", "studytime", "failures", "absences", "G1", "G2", "G3"]].head(8))

print("\\nStudents with G3 == 0 and G2 > 0:", int(((df["G3"] == 0) & (df["G2"] > 0)).sum()))
print("Students with G3 == 0 and G2 == 0:", int(((df["G3"] == 0) & (df["G2"] == 0)).sum()))

# IQR outlier summary for absences
q1, q3 = df["absences"].quantile([0.25, 0.75])
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr
abs_outliers = df[df["absences"] > upper_fence]
print(f"\\nAbsences IQR upper fence: {upper_fence:.1f} | Outliers above fence: {len(abs_outliers)} (max={df['absences'].max()})")
display(abs_outliers[["age", "failures", "absences", "G1", "G2", "G3"]].sort_values("absences", ascending=False).head(8))"""
))

cells.append(md(
    """**Data Cleaning Decisions:**
- **No missing values** and **no duplicate records** were found in `student-mat.csv`.
- All 17 categorical columns have clean, consistent labels without leading/trailing whitespace.
- All 16 numeric columns fall strictly within their documented ranges.
- **38 students have `G3 == 0`** (9.6% of the dataset), even though many had positive `G1`/`G2` scores and 0 recorded absences — this is a well-known characteristic of the UCI dataset (students who likely dropped out or did not sit the final exam). We **retain** these rows so the evaluation reflects the real benchmark dataset, and we note them explicitly when interpreting residuals.
- **15 high-absence values** exceed the IQR upper fence (`20.0`, max `75`). Because tree-based models (Decision Tree, Random Forest) are naturally robust to monotonic extreme values, we retain all valid absence records."""
))

# STEP 3
cells.append(md(
    """---
## Step 3: Exploratory Data Analysis (EDA)

We explore descriptive statistics, correlations with the target variable `G3`, and how final grades vary across key academic and demographic attributes (`studytime`, `failures`, `higher`, `schoolsup`, `internet`, `sex`, `school`)."""
))

cells.append(code(
    """print("Descriptive Statistics (Numeric Features):")
display(df.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(2))"""
))

cells.append(code(
    """# Correlations with G3
corr_matrix = df[num_cols_all].corr()
corr_with_g3 = corr_matrix["G3"].drop("G3").sort_values(ascending=False)
print("Pearson Correlation with Final Grade (G3):")
display(corr_with_g3.to_frame("Correlation with G3").round(4))

# Pass / fail rate (Portugal grading system: G3 >= 10 is passing)
pass_rate = (df["G3"] >= 10).mean() * 100
print(f"\\nPass rate (G3 >= 10): {pass_rate:.1f}% ({(df['G3'] >= 10).sum()} / {len(df)} students)")
print(f"Fail rate (G3 < 10):  {100 - pass_rate:.1f}% ({(df['G3'] < 10).sum()} / {len(df)} students)")"""
))

cells.append(code(
    """# Group-wise average G3 across important factors
group_features = ["studytime", "failures", "higher", "schoolsup", "internet", "address", "sex", "school", "Medu"]
for col in group_features:
    summary = df.groupby(col)["G3"].agg(["count", "mean", "median", "std"]).round(2)
    print(f"\\nG3 by {col}:")
    display(summary)"""
))

# STEP 4
cells.append(md(
    """---
## Step 4: Data Visualisation

Using **Matplotlib** and **Seaborn**, we create clear, publication-ready visualizations to communicate distributions, correlations, and feature relationships. Each figure is displayed inline and saved under `figures/`."""
))

cells.append(code(
    """# Figure 1: Grade distributions (G3 histogram + G1/G2/G3 boxplot)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

sns.histplot(df["G3"], bins=21, kde=True, color="#2563eb", edgecolor="white", ax=axes[0])
axes[0].axvline(df["G3"].mean(), color="#dc2626", linestyle="--", linewidth=1.8, label=f"Mean = {df['G3'].mean():.2f}")
axes[0].axvline(df["G3"].median(), color="#16a34a", linestyle="-.", linewidth=1.8, label=f"Median = {df['G3'].median():.1f}")
axes[0].set_title("Distribution of Final Grade (G3)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Final Grade (G3, scale 0-20)")
axes[0].set_ylabel("Number of Students")
axes[0].legend()

grades_long = df[["G1", "G2", "G3"]].melt(var_name="Period", value_name="Grade")
sns.boxplot(data=grades_long, x="Period", y="Grade", hue="Period", legend=False,
            palette=["#60a5fa", "#3b82f6", "#1d4ed8"], ax=axes[1])
axes[1].set_title("Comparison of Period Grades (G1, G2, G3)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Grading Period")
axes[1].set_ylabel("Grade (0-20)")

plt.tight_layout()
plt.savefig("figures/01_g3_distribution.png", bbox_inches="tight")
plt.show()"""
))

cells.append(code(
    """# Figure 2: Correlation heatmap of numeric features
plt.figure(figsize=(12, 9))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
    center=0, vmin=-1, vmax=1, linewidths=0.5, annot_kws={"size": 8}
)
plt.title("Correlation Heatmap of Numeric Features (student-mat.csv)", fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("figures/02_correlation_heatmap.png", bbox_inches="tight")
plt.show()"""
))

cells.append(code(
    """# Figure 3: Key academic and background factors vs G3
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

sns.boxplot(data=df, x="studytime", y="G3", hue="studytime", legend=False, palette="Blues", ax=axes[0, 0])
axes[0, 0].set_title("Final Grade (G3) by Weekly Study Time", fontweight="bold")
axes[0, 0].set_xlabel("Study Time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)")
axes[0, 0].set_ylabel("G3")

sns.boxplot(data=df, x="failures", y="G3", hue="failures", legend=False, palette="OrRd", ax=axes[0, 1])
axes[0, 1].set_title("Final Grade (G3) by Past Class Failures", fontweight="bold")
axes[0, 1].set_xlabel("Number of Past Failures")
axes[0, 1].set_ylabel("G3")

sns.boxplot(data=df, x="higher", y="G3", hue="higher", legend=False, palette="Set2", ax=axes[1, 0])
axes[1, 0].set_title("Final Grade (G3) by Desire for Higher Education", fontweight="bold")
axes[1, 0].set_xlabel("Wants Higher Education?")
axes[1, 0].set_ylabel("G3")

sns.boxplot(data=df, x="Medu", y="G3", hue="Medu", legend=False, palette="Greens", ax=axes[1, 1])
axes[1, 1].set_title("Final Grade (G3) by Mother's Education (Medu)", fontweight="bold")
axes[1, 1].set_xlabel("Mother's Education (0: None to 4: Higher)")
axes[1, 1].set_ylabel("G3")

plt.tight_layout()
plt.savefig("figures/03_categorical_eda.png", bbox_inches="tight")
plt.show()"""
))

cells.append(code(
    """# Figure 4: Previous grades & absences vs G3
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

sns.regplot(data=df, x="G1", y="G3", scatter_kws={"alpha": 0.55, "s": 30}, line_kws={"color": "#dc2626"}, ax=axes[0])
axes[0].set_title(f"G1 vs G3 (r = {corr_matrix.loc['G1', 'G3']:.2f})", fontweight="bold")
axes[0].set_xlabel("First Period Grade (G1)")
axes[0].set_ylabel("Final Grade (G3)")

sns.regplot(data=df, x="G2", y="G3", scatter_kws={"alpha": 0.55, "s": 30}, line_kws={"color": "#dc2626"}, ax=axes[1])
axes[1].set_title(f"G2 vs G3 (r = {corr_matrix.loc['G2', 'G3']:.2f})", fontweight="bold")
axes[1].set_xlabel("Second Period Grade (G2)")
axes[1].set_ylabel("Final Grade (G3)")

sns.scatterplot(data=df, x="absences", y="G3", hue="failures", palette="viridis", alpha=0.75, s=40, ax=axes[2])
axes[2].set_title("Absences vs G3 (Colored by Past Failures)", fontweight="bold")
axes[2].set_xlabel("Number of Absences")
axes[2].set_ylabel("Final Grade (G3)")
axes[2].legend(title="Failures", loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig("figures/04_absences_and_prev_grades.png", bbox_inches="tight")
plt.show()"""
))

# STEP 5
cells.append(md(
    """---
## Step 5: Training & Testing

We split the dataset into **80% training** (316 students) and **20% testing** (79 students) with `random_state=42`.  
- All preprocessing (`OneHotEncoder` for categorical columns, `StandardScaler` for numeric columns in Linear Regression) is fitted strictly inside `Pipeline` objects on the training set.
- Hyperparameter tuning uses **5-fold cross-validation (`KFold`)** on the training set only, keeping the test set completely unseen until final evaluation."""
))

cells.append(code(
    """target_col = "G3"
X = df.drop(columns=[target_col])
y = df[target_col]

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

print(f"Training set shape: {X_train.shape} | Target mean={y_train.mean():.2f}, std={y_train.std():.2f}")
print(f"Testing set shape:  {X_test.shape}  | Target mean={y_test.mean():.2f}, std={y_test.std():.2f}")
print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Preprocessors
preprocessor_tree = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical_features),
    ]
)

preprocessor_linear = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical_features),
    ]
)"""
))

# STEP 6
cells.append(md(
    """---
## Step 6: Model Implementation

As requested, **Decision Tree Regressor** is our **primary model**, explored in depth:
1. **Decision Tree Regressor (Baseline)** — unconstrained tree to demonstrate variance/overfitting.
2. **Decision Tree Regressor (Tuned via GridSearchCV)** — tuned across `criterion`, `max_depth`, `min_samples_split`, and `min_samples_leaf` using 5-fold CV.
3. **Decision Tree Regressor (Cost-Complexity Pruned)** — post-pruning using `ccp_alpha` selected via 5-fold CV.

To fulfill the assignment guideline of implementing **at least three ML algorithms** and comparing their performance, we also implement:
4. **Linear Regression** (with standardized numeric features)
5. **Random Forest Regressor** (baseline and tuned via `GridSearchCV`)

We then run a focused **ablation study without `G1` and `G2`** to evaluate how well all three algorithms predict final grades solely from behavioral, demographic, and past-failure data."""
))

cells.append(code(
    """def evaluate_model(name, estimator, X_tr, y_tr, X_te, y_te, cv_splitter):
    cv_r2 = cross_val_score(estimator, X_tr, y_tr, cv=cv_splitter, scoring="r2")
    cv_rmse = -cross_val_score(estimator, X_tr, y_tr, cv=cv_splitter, scoring="neg_root_mean_squared_error")

    y_tr_pred = estimator.predict(X_tr)
    y_te_pred = estimator.predict(X_te)

    return {
        "Model": name,
        "Train R2": r2_score(y_tr, y_tr_pred),
        "CV R2 (Mean)": cv_r2.mean(),
        "CV R2 (Std)": cv_r2.std(),
        "CV RMSE": cv_rmse.mean(),
        "Test MAE": mean_absolute_error(y_te, y_te_pred),
        "Test MSE": mean_squared_error(y_te, y_te_pred),
        "Test RMSE": root_mean_squared_error(y_te, y_te_pred),
        "Test R2": r2_score(y_te, y_te_pred),
    }, y_te_pred


# --- 6.1 Primary Model: Decision Tree Regressor (Baseline) ---
dtr_baseline = Pipeline([
    ("prep", preprocessor_tree),
    ("model", DecisionTreeRegressor(random_state=RANDOM_STATE)),
])
dtr_baseline.fit(X_train, y_train)
dt_base_node = dtr_baseline.named_steps["model"]
print(f"Baseline Decision Tree depth={dt_base_node.get_depth()}, leaves={dt_base_node.get_n_leaves()}")

# --- 6.2 Overfitting analysis across max_depth (1 to 15) ---
depths = list(range(1, 16))
train_r2_scores, cv_r2_means, cv_r2_stds = [], [], []
for d in depths:
    pipe_d = Pipeline([
        ("prep", preprocessor_tree),
        ("model", DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)),
    ])
    pipe_d.fit(X_train, y_train)
    train_r2_scores.append(r2_score(y_train, pipe_d.predict(X_train)))
    cv_scores_d = cross_val_score(pipe_d, X_train, y_train, cv=cv, scoring="r2")
    cv_r2_means.append(cv_scores_d.mean())
    cv_r2_stds.append(cv_scores_d.std())

best_depth_idx = int(np.argmax(cv_r2_means))
print(f"Best single max_depth on 5-fold CV R2: depth={depths[best_depth_idx]} (CV R2={cv_r2_means[best_depth_idx]:.4f})")

plt.figure(figsize=(9, 4.8))
plt.plot(depths, train_r2_scores, marker="o", linewidth=2, color="#2563eb", label="Train R²")
plt.plot(depths, cv_r2_means, marker="s", linewidth=2, color="#dc2626", label="5-Fold CV R²")
cv_arr = np.array(cv_r2_means)
std_arr = np.array(cv_r2_stds)
plt.fill_between(depths, cv_arr - std_arr, cv_arr + std_arr, color="#dc2626", alpha=0.12, label="CV ±1 std")
plt.axvline(depths[best_depth_idx], color="#16a34a", linestyle="--", label=f"Best CV depth = {depths[best_depth_idx]}")
plt.title("Decision Tree Regressor: Bias–Variance Tradeoff vs. Tree Depth", fontsize=12, fontweight="bold")
plt.xlabel("max_depth")
plt.ylabel("R² Score")
plt.xticks(depths)
plt.ylim(-0.1, 1.05)
plt.legend()
plt.tight_layout()
plt.savefig("figures/05_decision_tree_depth_tuning.png", bbox_inches="tight")
plt.show()"""
))

cells.append(code(
    """# --- 6.3 Primary Model: Hyperparameter-Tuned Decision Tree Regressor (GridSearchCV) ---
dtr_pipe = Pipeline([
    ("prep", preprocessor_tree),
    ("model", DecisionTreeRegressor(random_state=RANDOM_STATE)),
])

dtr_param_grid = {
    "model__criterion": ["squared_error", "absolute_error"],
    "model__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
    "model__min_samples_split": [2, 5, 10, 15],
    "model__min_samples_leaf": [1, 2, 4, 6],
}

dtr_grid = GridSearchCV(
    dtr_pipe, param_grid=dtr_param_grid, cv=cv, scoring="r2", n_jobs=1
)
dtr_grid.fit(X_train, y_train)
dtr_tuned = dtr_grid.best_estimator_
dt_tuned_node = dtr_tuned.named_steps["model"]

print("Best GridSearchCV Params (Decision Tree Regressor):")
print(dtr_grid.best_params_)
print(f"Best 5-fold CV R2: {dtr_grid.best_score_:.4f}")
print(f"Tuned tree depth={dt_tuned_node.get_depth()}, leaves={dt_tuned_node.get_n_leaves()}")

# --- 6.4 Cost-Complexity Pruning (ccp_alpha) for Decision Tree Regressor ---
X_train_enc = preprocessor_tree.fit_transform(X_train)
pruning_path = DecisionTreeRegressor(random_state=RANDOM_STATE).cost_complexity_pruning_path(X_train_enc, y_train)
# Sample unique non-negative alphas evenly (excluding the trivial last alpha that leaves only root)
unique_alphas = np.unique(pruning_path.ccp_alphas[:-1])
if len(unique_alphas) > 30:
    idxs = np.linspace(0, len(unique_alphas) - 1, 30, dtype=int)
    unique_alphas = unique_alphas[idxs]
alpha_scores = []
for alpha in unique_alphas:
    p = Pipeline([
        ("prep", preprocessor_tree),
        ("model", DecisionTreeRegressor(random_state=RANDOM_STATE, ccp_alpha=float(alpha))),
    ])
    alpha_scores.append(cross_val_score(p, X_train, y_train, cv=cv, scoring="r2").mean())

best_alpha_idx = int(np.argmax(alpha_scores))
best_alpha = float(unique_alphas[best_alpha_idx])
dtr_pruned = Pipeline([
    ("prep", preprocessor_tree),
    ("model", DecisionTreeRegressor(random_state=RANDOM_STATE, ccp_alpha=best_alpha)),
])
dtr_pruned.fit(X_train, y_train)
dt_pruned_node = dtr_pruned.named_steps["model"]
print(f"\\nBest ccp_alpha={best_alpha:.4f} (CV R2={alpha_scores[best_alpha_idx]:.4f}) | "
      f"Pruned depth={dt_pruned_node.get_depth()}, leaves={dt_pruned_node.get_n_leaves()}")"""
))

cells.append(code(
    """# Visualize the tuned Decision Tree Regressor structure & rules
feature_names_tree = dtr_tuned.named_steps["prep"].get_feature_names_out()
clean_feature_names = [f.replace("num__", "").replace("cat__", "") for f in feature_names_tree]

plt.figure(figsize=(20, 9))
plot_tree(
    dt_tuned_node,
    feature_names=clean_feature_names,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=9,
    precision=2,
)
plt.title(
    f"Tuned Decision Tree Regressor Structure (Top 3 Levels Shown; Full Depth = {dt_tuned_node.get_depth()})",
    fontsize=14,
    fontweight="bold",
    pad=12,
)
plt.tight_layout()
plt.savefig("figures/06_decision_tree_structure.png", bbox_inches="tight")
plt.show()

print("Text Representation of Tuned Decision Tree (Top 3 Levels):")
print(export_text(dt_tuned_node, feature_names=clean_feature_names, max_depth=3, decimals=2))"""
))

cells.append(code(
    """# --- 6.5 Comparison Models: Linear Regression & Random Forest Regressor ---
lr_model = Pipeline([
    ("prep", preprocessor_linear),
    ("model", LinearRegression()),
])
lr_model.fit(X_train, y_train)

rf_pipe = Pipeline([
    ("prep", preprocessor_tree),
    ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
])
rf_param_grid = {
    "model__n_estimators": [200],
    "model__max_depth": [None, 6, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.7, 1.0],
}
rf_grid = GridSearchCV(
    rf_pipe, param_grid=rf_param_grid, cv=cv, scoring="r2", n_jobs=1
)
rf_grid.fit(X_train, y_train)
rf_tuned = rf_grid.best_estimator_

print("Linear Regression trained successfully.")
print("Best GridSearchCV Params (Random Forest Regressor):")
print(rf_grid.best_params_)
print(f"Best 5-fold CV R2 (RF): {rf_grid.best_score_:.4f}")"""
))

# Save primary model
cells.append(code(
    """# Select the best Decision Tree variant by 5-fold CV R2 as the saved primary artifact
if dtr_grid.best_score_ >= alpha_scores[best_alpha_idx]:
    primary_dtr_name = "Decision Tree Regressor (Tuned)"
    primary_dtr_model = dtr_tuned
else:
    primary_dtr_name = "Decision Tree Regressor (Pruned)"
    primary_dtr_model = dtr_pruned

joblib.dump(primary_dtr_model, "models/decision_tree_regressor.joblib")
print(f"Saved primary model: {primary_dtr_name} -> models/decision_tree_regressor.joblib")"""
))

# STEP 7
cells.append(md(
    """---
## Step 7: Model Evaluation & Comparison

We evaluate all models on **identical 80/20 splits** and **5-fold cross-validation** using:
- **MAE** (Mean Absolute Error) — average absolute grade error in points (0–20 scale)
- **MSE** (Mean Squared Error) — penalizes larger errors heavily
- **RMSE** (Root Mean Squared Error) — error standard scale (points)
- **R²** (Coefficient of Determination) — proportion of variance in `G3` explained (higher is better)
- **Train R² vs. CV/Test R²** — overfitting diagnostic"""
))

cells.append(code(
    """models = [
    ("Decision Tree Regressor (Baseline)", dtr_baseline),
    ("Decision Tree Regressor (Tuned)", dtr_tuned),
    ("Decision Tree Regressor (Pruned)", dtr_pruned),
    ("Linear Regression", lr_model),
    ("Random Forest Regressor (Tuned)", rf_tuned),
]

results = []
predictions = {}
for name, est in models:
    metrics, y_pred = evaluate_model(name, est, X_train, y_train, X_test, y_test, cv)
    results.append(metrics)
    predictions[name] = y_pred

results_df = pd.DataFrame(results).sort_values("Test R2", ascending=False).reset_index(drop=True)
results_df.to_csv("model_comparison.csv", index=False)

print("Model Performance Comparison Table (sorted by Test R2):")
display(results_df.round(4))"""
))

cells.append(code(
    """# Figure 8: Visual model comparison (MAE, RMSE, Test R2 & CV R2)
plot_df = results_df.copy()
short_names = [
    n.replace("Decision Tree Regressor", "Decision Tree")
     .replace("Random Forest Regressor", "Random Forest")
    for n in plot_df["Model"]
]
plot_df["Short"] = short_names

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

sns.barplot(data=plot_df, y="Short", x="Test R2", hue="Short", legend=False, palette="Blues_r", ax=axes[0])
axes[0].set_title("Test R² Score (Higher is Better)", fontweight="bold")
axes[0].set_xlabel("R²")
axes[0].set_ylabel("")
axes[0].set_xlim(0, 1.0)
for i, v in enumerate(plot_df["Test R2"]):
    axes[0].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=9)

sns.barplot(data=plot_df, y="Short", x="Test RMSE", hue="Short", legend=False, palette="Oranges_r", ax=axes[1])
axes[1].set_title("Test RMSE in Grade Points (Lower is Better)", fontweight="bold")
axes[1].set_xlabel("RMSE")
axes[1].set_ylabel("")
axes[1].set_xlim(0, plot_df["Test RMSE"].max() * 1.25)
for i, v in enumerate(plot_df["Test RMSE"]):
    axes[1].text(v + 0.04, i, f"{v:.3f}", va="center", fontsize=9)

sns.barplot(data=plot_df, y="Short", x="Test MAE", hue="Short", legend=False, palette="Greens_r", ax=axes[2])
axes[2].set_title("Test MAE in Grade Points (Lower is Better)", fontweight="bold")
axes[2].set_xlabel("MAE")
axes[2].set_ylabel("")
axes[2].set_xlim(0, plot_df["Test MAE"].max() * 1.25)
for i, v in enumerate(plot_df["Test MAE"]):
    axes[2].text(v + 0.03, i, f"{v:.3f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("figures/08_model_comparison.png", bbox_inches="tight")
plt.show()"""
))

cells.append(code(
    """# Figure 9: Actual vs Predicted and Residual Analysis for Primary Decision Tree Regressor
y_pred_primary = predictions[primary_dtr_name]
residuals_primary = y_test.values - y_pred_primary

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Primary Decision Tree: Actual vs Predicted
axes[0].scatter(y_test, y_pred_primary, alpha=0.75, color="#2563eb", edgecolor="white", s=55)
axes[0].plot([0, 20], [0, 20], "r--", linewidth=1.8, label="Perfect Prediction")
axes[0].set_title(f"{primary_dtr_name.replace('Regressor ', '')}\\nActual vs. Predicted", fontweight="bold")
axes[0].set_xlabel("Actual Final Grade (G3)")
axes[0].set_ylabel("Predicted Final Grade (G3)")
axes[0].legend()

# Primary Decision Tree: Residuals
axes[1].scatter(y_pred_primary, residuals_primary, alpha=0.75, color="#0d9488", edgecolor="white", s=55)
axes[1].axhline(0, color="#dc2626", linestyle="--", linewidth=1.8)
axes[1].set_title("Primary Decision Tree: Residuals", fontweight="bold")
axes[1].set_xlabel("Predicted Final Grade (G3)")
axes[1].set_ylabel("Residual (Actual - Predicted)")

# Overlay comparison: Actual vs Predicted across all 3 algorithm families
axes[2].scatter(y_test, y_pred_primary, alpha=0.65, label="Decision Tree", s=40, color="#2563eb")
axes[2].scatter(y_test, predictions["Linear Regression"], alpha=0.55, label="Linear Regression", s=40, marker="^", color="#f59e0b")
axes[2].scatter(y_test, predictions["Random Forest Regressor (Tuned)"], alpha=0.55, label="Random Forest", s=40, marker="s", color="#16a34a")
axes[2].plot([0, 20], [0, 20], "k--", linewidth=1.4, label="Ideal")
axes[2].set_title("3-Algorithm Comparison: Actual vs. Predicted", fontweight="bold")
axes[2].set_xlabel("Actual G3")
axes[2].set_ylabel("Predicted G3")
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("figures/09_actual_vs_predicted_residuals.png", bbox_inches="tight")
plt.show()

# Sample predictions table
sample_pred_df = pd.DataFrame({
    "G1": X_test["G1"].values,
    "G2": X_test["G2"].values,
    "absences": X_test["absences"].values,
    "failures": X_test["failures"].values,
    "Actual G3": y_test.values,
    "DT Predicted": np.round(y_pred_primary, 2),
    "DT Error": np.round(residuals_primary, 2),
    "LR Predicted": np.round(predictions["Linear Regression"], 2),
    "RF Predicted": np.round(predictions["Random Forest Regressor (Tuned)"], 2),
})
print("Sample Test Set Predictions (first 12 students):")
display(sample_pred_df.head(12))

print("\\nLargest Absolute Prediction Errors (Primary Decision Tree):")
display(sample_pred_df.reindex(sample_pred_df["DT Error"].abs().sort_values(ascending=False).index).head(5))"""
))

# Feature importance + Ablation without G1/G2
cells.append(md(
    """### Ablation Analysis: Predicting `G3` Without Previous Grades (`G1`, `G2`)

Because `G2` alone has a correlation of `r = 0.90` with `G3`, models trained *with* `G1` and `G2` naturally put almost all importance on previous grades. What if we want to predict student performance **early in the semester** (before `G1` and `G2` exist) using only study habits, attendance, past failures, and demographics? Below we compare all three algorithms without `G1`/`G2` and inspect feature importances side by side."""
))

cells.append(code(
    """X_no_grades = df.drop(columns=["G1", "G2", "G3"])
num_ng = X_no_grades.select_dtypes(include="number").columns.tolist()
cat_ng = X_no_grades.select_dtypes(exclude="number").columns.tolist()

X_tr_ng, X_te_ng, y_tr_ng, y_te_ng = train_test_split(
    X_no_grades, y, test_size=0.2, random_state=RANDOM_STATE
)

prep_tree_ng = ColumnTransformer([
    ("num", "passthrough", num_ng),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_ng),
])
prep_lin_ng = ColumnTransformer([
    ("num", StandardScaler(), num_ng),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_ng),
])

dtr_ng_grid = GridSearchCV(
    Pipeline([("prep", prep_tree_ng), ("model", DecisionTreeRegressor(random_state=RANDOM_STATE))]),
    param_grid={
        "model__max_depth": [2, 3, 4, 5, 6, 8],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [2, 5, 10, 15],
    },
    cv=cv, scoring="r2", n_jobs=1,
).fit(X_tr_ng, y_tr_ng)

lr_ng = Pipeline([("prep", prep_lin_ng), ("model", LinearRegression())]).fit(X_tr_ng, y_tr_ng)

rf_ng_grid = GridSearchCV(
    Pipeline([("prep", prep_tree_ng), ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1))]),
    param_grid={
        "model__n_estimators": [200],
        "model__max_depth": [None, 6, 10],
        "model__min_samples_leaf": [2, 4, 6],
    },
    cv=cv, scoring="r2", n_jobs=1,
).fit(X_tr_ng, y_tr_ng)

ng_results = []
for name, est in [
    ("Decision Tree Regressor (Tuned, No G1/G2)", dtr_ng_grid.best_estimator_),
    ("Linear Regression (No G1/G2)", lr_ng),
    ("Random Forest Regressor (Tuned, No G1/G2)", rf_ng_grid.best_estimator_),
]:
    m, _ = evaluate_model(name, est, X_tr_ng, y_tr_ng, X_te_ng, y_te_ng, cv)
    ng_results.append(m)

ng_results_df = pd.DataFrame(ng_results).sort_values("Test R2", ascending=False).reset_index(drop=True)
ng_results_df.to_csv("model_comparison_no_g1g2.csv", index=False)
print("Ablation Comparison (Without G1 & G2):")
display(ng_results_df.round(4))
print("Best DT params (No G1/G2):", dtr_ng_grid.best_params_)"""
))

cells.append(code(
    """# Figure 7: Feature importances from tuned Decision Tree Regressor (with and without G1/G2)
def get_top_importances(fitted_pipe, top_n=12):
    raw_names = fitted_pipe.named_steps["prep"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
    imps = fitted_pipe.named_steps["model"].feature_importances_
    s = pd.Series(imps, index=clean_names).sort_values(ascending=False).head(top_n)
    return s[s > 0]

imp_with = get_top_importances(primary_dtr_model, top_n=12)
imp_without = get_top_importances(dtr_ng_grid.best_estimator_, top_n=12)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

imp_with.sort_values().plot(kind="barh", color="#2563eb", ax=axes[0])
axes[0].set_title("Decision Tree Feature Importances (With G1 & G2)", fontweight="bold")
axes[0].set_xlabel("Importance")

imp_without.sort_values().plot(kind="barh", color="#0d9488", ax=axes[1])
axes[1].set_title("Decision Tree Feature Importances (Without G1 & G2)", fontweight="bold")
axes[1].set_xlabel("Importance")

plt.tight_layout()
plt.savefig("figures/07_feature_importance_dtr.png", bbox_inches="tight")
plt.show()

print("Top feature importances (With G1 & G2):")
display(imp_with.to_frame("Importance").round(4))
print("\\nTop feature importances (Without G1 & G2):")
display(imp_without.to_frame("Importance").round(4))"""
))

# STEP 8
cells.append(md(
    """---
## Step 8: Final Observations & Conclusion

### Key Findings
1. **Dominant Predictors:** Previous period grades (`G2`, `r = 0.90` and `G1`, `r = 0.80`) are overwhelmingly the strongest predictors of final Math grade (`G3`). In the early-warning scenario without `G1`/`G2`, **`failures`**, **`absences`**, and student/family background features become the primary splits in the Decision Tree Regressor.
2. **Decision Tree Overfitting & Tuning Impact:** The unconstrained baseline `DecisionTreeRegressor` memorizes the training set (`Train R² = 1.000`) and generalizes poorly compared to tuned/pruned trees. Applying depth limits, minimum leaf constraints (`GridSearchCV`), and cost-complexity pruning (`ccp_alpha`) dramatically shrinks the train-vs-CV gap and improves out-of-sample RMSE and `R²`.
3. **Model Comparison:** All three algorithm families (**Decision Tree Regressor**, **Linear Regression**, and **Random Forest Regressor**) achieve strong predictive accuracy when `G1` and `G2` are available. The exact metrics printed in Step 7 (`model_comparison.csv`) show the quantitative trade-off between single-tree interpretability (Decision Tree), linear simplicity (Linear Regression), and ensemble accuracy (Random Forest).
4. **Effect of Zero Scores:** The 38 students with `G3 == 0` account for the largest prediction residuals across every model because some students earned passing `G1`/`G2` grades yet received a final score of `0` (likely due to exam absence or withdrawal).
5. **Early Prediction Limitation:** Without `G1` and `G2`, all three regression models experience a sharp drop in `R²`, confirming that behavioral and demographic attributes alone explain only a modest share of final exam variance.

### Final Conclusion
Using the **Decision Tree Regressor** as our primary model provides an interpretable, rule-based solution that directly captures nonlinear interactions—especially around **`G2`**, **`G1`**, **`absences`**, and **`failures`**—while avoiding black-box complexity. After proper hyperparameter tuning and cross-validation, it substantially outperforms the unpruned baseline tree and remains competitive with Linear Regression and Random Forest Regressor.

### Potential Future Improvements
- Separate modeling for predicting dropout (`G3 == 0`) with a **classifier** followed by regression on non-zero final grades (`G3 > 0`).
- Incorporate `student-por.csv` properly with group-aware splitting (`GroupKFold`) to avoid duplicating overlapping students across folds.
- Engineer composite indicators (e.g., `grade_trend = G2 - G1`, `parent_edu_avg = (Medu + Fedu) / 2`, `total_alc = Dalc + Walc`)."""
))

nb.cells = cells

output_path = "Student_Performance_Prediction.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Successfully wrote {output_path} with {len(nb.cells)} cells.")
