# Hydrogen Embrittlement Predictor

Machine learning models predicting Total Elongation (%) as a ductility proxy for hydrogen embrittlement severity in API 5L pipeline steel grades (X42–X120) under hydrogen–natural gas blending conditions.

**Live App:** https://hydrogen-embrittlement-predictor-izjid3qo2vvqmwamsyoqdb.streamlit.app/

---

## Overview

Hydrogen blending with natural gas is a promising way to leverage existing pipeline infrastructure for hydrogen transport, but it introduces hydrogen embrittlement (HE) risk in pipeline steels. Direct experimental testing across all combinations of pressure, blending percentage, temperature, and steel grade is hazardous and impractical.

This project applies machine learning to predict Total Elongation (%), a measure of ductility loss due to hydrogen embrittlement, enabling rapid, safe risk assessment for untested operating conditions.


- **Dataset:** 215 experimental samples from published literature, 7 pipeline steel grades (X42–X120), 12 input features
- **External validation:** 27 independent held-out samples, evaluated without retraining
- **Feature importance:** Uniform Elongation (66.1%) and H₂ Blending Percentage (11.5%) are the dominant predictors
- **Parametric sensitivity study:** Multi-baseline and single-baseline sweeps across all 12 input features confirm physically consistent, model-agnostic trends

## Repository Structure
.
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── rf_model.pkl                    # Trained Random Forest model
├── xgb_model.pkl                   # Trained XGBoost model
├── scaler.pkl                      # Fitted MinMaxScaler
├── Raw 215 data.xlsx / .csv        # Training dataset
├── Validation file*.xlsx           # External validation data
├── RF MODEL TRAINING -1.ipynb      # Model training & evaluation notebook
├── feature_sweep_plots/            # Single-baseline sweep plots (12 features)
├── Steel type/                     # Multi-baseline parametric study — Steel Grade
├── Total pressure/                 # Multi-baseline parametric study — Gas Pressure
├── Test condition/                 # Multi-baseline parametric study — Test Condition
├── Feature plots/                  # Additional feature sweep plot archives
└── *.png                           # Model evaluation plots (correlation heatmap,
feature importance, predicted vs actual, etc.)

## Methodology

1. **Data preprocessing:** Missing value removal, MinMax normalization, 80/20 train-test split (random_state=42)
2. **Model training:** Random Forest and XGBoost regressors, tuned via GridSearchCV with 5-fold cross-validation
3. **Evaluation:** R², RMSE, MAE on held-out test set; 5-fold CV for split-robustness check
4. **Feature importance analysis:** Identifies key physical drivers of embrittlement severity
5. **Parametric sensitivity study:** Isolates the effect of individual input variables via synthetic single-variable sweeps, cross-validated between two independently trained model architectures (bagging vs. boosting)
6. **External validation:** Independent 27-sample dataset to confirm generalization beyond the training distribution
7. **Deployment:** Interactive Streamlit web application for real-time predictions

## Running Locally

```bash
git clone https://github.com/Prasi24bms017/Hydrogen-Embrittlement-Predictor.git
cd Hydrogen-Embrittlement-Predictor
pip install -r requirements.txt
streamlit run app.py
```

## Application Features

- Inputs presented using standard API 5L pipeline grade designations (X42–X120)
- Predictions from both Random Forest and XGBoost shown side by side
- Uncertainty bounds (±RMSE) provided alongside point predictions
- Simplified interface — Uniform Elongation excluded from user input (handled internally) for ease of use in operational screening contexts

## Project Information

Developed as part of the SPARK 2026 Internship, Department of Metallurgical and Materials Engineering, IIT Roorkee.

**Supervisor:** Prof. Sourav Das
**Institute:** National Institute of Technology, Hamirpur

## Future Work

- Expand dataset coverage across a wider range of steel grades and operating conditions
- Incorporate fracture mechanics-based features
- Benchmark against an ANN architecture for cross-model comparison
