# CodeAlpha Data Science Task 3: Car Price Prediction with Machine Learning

*(Suggested GitHub repository name per CodeAlpha instructions: `CodeAlpha_Car_Price_Prediction`)*

## Overview
This project predicts used vehicle resale prices (`Selling_Price` in INR Lakhs) from vehicle specifications, usage, and brand/segment features in `car data.csv`.

## Folder Contents
- `car data.csv` — Dataset (301 rows originally, 299 after removing 2 duplicate rows)
- `car_price_prediction.py` — End-to-end data cleaning, feature engineering, EDA plotting, regression comparison, evaluation, and prediction script
- `requirements.txt` — Python dependencies
- `outputs/` — Generated charts, saved model pipeline (`car_price_best_model.joblib`), and `metrics_summary.json`

## Data Preprocessing & Feature Engineering
1. **Deduplication**: Removed 2 exact duplicate rows (301 → 299 rows; 0 missing values).
2. **Engineered Features**:
   - `Vehicle_Age = 2019 - Year` (capturing depreciation over time, range `1..16` years)
   - `Kms_Per_Year = Driven_kms / Vehicle_Age` (usage intensity)
   - `Brand` extracted and normalized from `Car_Name` (capturing brand goodwill)
3. **Leak-Free Preprocessing Pipeline (`ColumnTransformer`)**:
   - `StandardScaler` for numeric features (`Present_Price`, `Vehicle_Age`, `Driven_kms`, `Kms_Per_Year`, `Owner`)
   - `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)` for categorical features (`Fuel_Type`, `Selling_type`, `Transmission`, `Brand`)

## Observed Results (80/20 Split: 239 Train / 60 Test)
| Model | 5-Fold CV R² | Test R² | Test MAE (Lakhs) | Test RMSE (Lakhs) |
|---|---:|---:|---:|---:|
| **Extra Trees** | **0.8909 (±0.0883)** | **0.8609** | **0.8527** | **1.8936** |
| Log-Target GBR (`log1p`/`expm1`) | 0.8971 (±0.1223) | 0.8391 | 0.9587 | 2.0364 |
| Lasso Regression | 0.8745 (±0.0370) | 0.7526 | 1.4977 | 2.5250 |
| Ridge Regression | 0.8666 (±0.0385) | 0.7159 | 1.5470 | 2.7061 |
| Linear Regression | 0.8628 (±0.0409) | 0.7126 | 1.5467 | 2.7215 |
| Gradient Boosting | 0.8845 (±0.1068) | 0.6749 | 1.2288 | 2.8945 |
| Random Forest | 0.8922 (±0.0850) | 0.4961 | 1.4678 | 3.6039 |

- **Best Model**: Extra Trees Regressor (`R² = 0.8609`, `MAE = 0.8527 Lakhs`, `RMSE = 1.8936 Lakhs`).

## How to Run
```bash
pip install -r requirements.txt
python car_price_prediction.py
```
