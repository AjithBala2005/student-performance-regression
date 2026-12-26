# Student Performance Prediction (Decision Tree Regressor)

Regression project predicting students' final Mathematics examination scores (`G3`, scale `0–20`) using the [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance), implemented following the 8-step ML project guidelines with **Decision Tree Regressor** as the primary model alongside **Linear Regression** and **Random Forest Regressor** for comparison.

## Project Structure

```text
.
├── Student_Performance_Prediction.ipynb   # Complete executed notebook (Steps 1–8)
├── PROJECT_REPORT.md                      # Structured 9-section project report
├── model_comparison.csv                   # Evaluation metrics (with G1 & G2)
├── model_comparison_no_g1g2.csv           # Ablation metrics (without G1 & G2)
├── data/
│   ├── student-mat.csv                    # Primary dataset (Math, 395 × 33)
│   ├── student-por.csv                    # Portuguese course dataset (649 × 33)
│   ├── student.txt                        # Official attribute documentation
│   └── student-merge.R                    # UCI overlapping-student reference script
├── figures/                               # Generated Matplotlib & Seaborn charts (9 PNGs)
├── models/
│   └── decision_tree_regressor.joblib     # Saved primary tuned Decision Tree pipeline
├── build_notebook.py                      # Script to regenerate the .ipynb source
├── execute_notebook.py                    # In-process notebook executor & validator
└── student.zip                            # Original UCI dataset archive
```

## Model Performance Summary

Evaluated on an 80/20 split (`random_state=42`) and 5-fold cross-validation (`student-mat.csv`):

| Model | Train R² | CV R² (Mean) | CV RMSE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest Regressor (Tuned) | 0.9850 | **0.8970** | **1.4459** | 1.1608 | **1.9277** | **0.8188** |
| Decision Tree Regressor (Pruned, `ccp_alpha=0.0270`) | 0.9732 | 0.8460 | 1.7582 | **1.1150** | 1.9777 | 0.8093 |
| Decision Tree Regressor (Baseline) | 1.0000 | 0.8033 | 2.0036 | 1.1392 | 2.0500 | 0.7950 |
| Linear Regression | 0.8656 | 0.8039 | 1.9869 | 1.6467 | 2.3784 | 0.7241 |
| Decision Tree Regressor (Tuned, `max_depth=5`) | 0.9425 | **0.8709** | **1.6314** | 1.4114 | 2.4604 | 0.7048 |

See [`PROJECT_REPORT.md`](PROJECT_REPORT.md) and [`Student_Performance_Prediction.ipynb`](Student_Performance_Prediction.ipynb) for the ablation study (without `G1`/`G2`), residual analysis, and explanation of why `absences == 0` explains the single-tree test-split variance.

## How to Reproduce

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib nbformat ipykernel
python build_notebook.py
python execute_notebook.py Student_Performance_Prediction.ipynb
```

Or open `Student_Performance_Prediction.ipynb` directly in Jupyter Notebook, JupyterLab, VS Code, or Google Colab.

## Dataset Attribution

Cortez, P. & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/320/student+performance
