# Used Car Price Prediction — Data Science Mid-Term

> An end-to-end supervised regression study on used vehicle listing prices across the US and Canadian automotive markets, comparing linear baseline models against regularised and polynomial-enhanced alternatives.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Domain & Motivation](#domain--motivation)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Methodology](#methodology)
- [Results](#results)
- [Dependencies](#dependencies)
- [How to Run](#how-to-run)
- [References](#references)

---

## Project Overview

This project builds and evaluates regression models that predict the **listing price of used vehicles** using real dealer inventory data from the US and Canada. The study demonstrates a complete machine learning workflow — from raw data ingestion through preprocessing, exploratory analysis, model training, cross-validation, and feature engineering — and compares model behaviour across two national markets.

**Submitted:** January 6, 2026 — Data Science Mid-Term Assessment

---

## Domain & Motivation

The used car market is a context in which dealers, marketplace operators, and private buyers require rapid and consistent price estimates to support listing decisions and market monitoring. Listing price is a continuous numerical target with clear explainable relationships to vehicle attributes (mileage, model year, engine displacement), making regression a natural and interpretable choice.

**Objectives:**

1. Build a regression pipeline that predicts a vehicle's listing price from available attributes.
2. Evaluate how a simple linear regression baseline compares against regularised models (Ridge) and polynomial-enhanced pipelines.
3. Demonstrate a complete end-to-end ML workflow including preprocessing, statistical analysis, visualisation, model training, cross-validation, and evaluation using standard regression metrics.
4. Examine how model behaviour differs between the US and Canadian subsets — treating each market independently to avoid misleading cross-currency and cross-distribution comparisons.

---

## Dataset

**Source:** "Used Cars Listings for US & Canada" — [Kaggle](https://www.kaggle.com)

| Property | US | Canada |
|----------|----|--------|
| Raw rows | 7,104,304 | 393,603 |
| Columns | 21 | 21 |
| Sampled rows | 5,000 | 5,000 |

The dataset contains real dealer listing records with a mix of numerical and categorical features. The target variable (`price`) is numerical and continuous.

**Features (21 columns):**

| Feature | Type | Description |
|---------|------|-------------|
| `price` | float64 | Target — listing price |
| `miles` | float64 | Odometer reading |
| `year` | float64 | Model year (filtered to 2017–2022) |
| `engine_size` | float64 | Engine displacement (litres) |
| `make` | object | Vehicle manufacturer |
| `model` | object | Vehicle model name |
| `trim` | object | Trim level |
| `body_type` | object | Body style (Sedan, SUV, etc.) |
| `vehicle_type` | object | Car / Truck / etc. |
| `drivetrain` | object | FWD / RWD / 4WD / AWD |
| `transmission` | object | Automatic / Manual |
| `fuel_type` | object | Fuel classification |
| `engine_block` | object | Engine block type (I, V, etc.) |
| `state` / `city` | object | Seller location |
| `country` | object | US or CA (added during processing) |

Identifier and location fields (`id`, `vin`, `stock_no`, `street`, `zip`, `seller_name`) were dropped as non-informative for modelling.

---

## Repository Structure

```
Data_Science/
│
├── Data_Science_Mid_Term_Final.pdf    # Full submission report with code, outputs & analysis
└── README.md
```

> **Note:** The raw data files (`used_cars_us.csv`, `used_cars_ca.csv`) are not included in this repository due to their large size (~1.1 GB for US). They can be downloaded from Kaggle and placed in the same directory as the notebook before running.

---

## Methodology

### 1. Data Loading & Integration

Both country CSVs are loaded with `pandas.read_csv`. A `country` column (`"US"` / `"CA"`) is added to each subset before concatenating into a single combined DataFrame (7,497,907 rows × 22 columns).

### 2. Preprocessing

A multi-stage preprocessing pipeline is applied:

- **Column removal:** Identifier and address fields dropped (`id`, `vin`, `stock_no`, `street`, `zip`, `seller_name`).
- **Target filtering:** Rows with missing `price` values are separated and excluded from training. Rows with `price ≤ 0` are also removed.
- **Year filtering:** Dataset restricted to model years 2017–2022 for a consistent recent market window.
- **Imputation:** Numeric columns (`miles`, `engine_size`) are imputed with the column mean; categorical columns are imputed with the column mode.
- **Balanced sampling:** 5,000 records are drawn per country (total 10,000) using stratified group-based sampling (`random_state=2001`) to prevent the US dataset from dominating model training.

**Final cleaned shape:** (10,000 × 16), zero missing values.

### 3. Statistical Analysis

Summary statistics (mean, median, IQR, skewness, kurtosis) are computed separately for each country to respect different currency scales:

| Metric | US | CA |
|--------|----|----|
| Price mean | $32,813 | $31,631 |
| Price median | $29,000 | $26,995 |
| Price skewness | 5.15 | 8.64 |
| Miles mean | 32,331 | 46,447 |
| Engine size mean | 3.03 L | 2.74 L |

Price is strongly right-skewed in both markets, driven by a small number of high-value listings. Log-transforming price (`log(1 + price)`) produces a near-symmetric KDE, indicating that log-space would improve linear model fit.

### 4. Exploratory Data Analysis & Visualisation

Key visualisations produced:

- Histogram and KDE of raw and log-transformed listing prices per country.
- Scatter regression plots of price vs. mileage and price vs. model year.
- Correlation heatmaps for numeric features (`price`, `miles`, `year`, `engine_size`).
- Boxplots of price distribution by transmission type.
- Bar charts of top-10 makes and models by listing count (US vs. CA comparison).

**Key findings:**
- `engine_size` has the strongest positive numeric correlation with price (US: +0.54, CA: +0.45).
- `miles` is negatively correlated with price (US: −0.22, CA: −0.24), consistent with depreciation through usage.
- `year` is positively correlated with price (US: +0.27, CA: +0.28).
- Ford is the most frequently listed make in both countries, but the US list is dominated by large SUVs while the CA list skews toward compact sedans.

### 5. Model Training

Models are trained **separately for each country** using an `sklearn` Pipeline with a `ColumnTransformer`:

- **Numerical transformer:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical transformer:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)`

An 80/20 stratified train/test split (`random_state=2001`) is applied. Two model classes are evaluated:

| Model | Description |
|-------|-------------|
| `LinearRegression` | OLS linear regression — interpretable baseline |
| `Ridge(alpha=1.0)` | L2-regularised linear regression — controls multicollinearity from one-hot expansion |

### 6. Cross-Validation

5-fold cross-validation (KFold, shuffled, `random_state=2001`) is applied on the training split using `neg_root_mean_squared_error` as the scoring criterion.

### 7. Feature Engineering

Degree-2 polynomial features are constructed for the three numerical predictors (`miles`, `year`, `engine_size`), introducing squared terms and pairwise interaction terms. The same categorical encoding is preserved. Both `LinearRegression` and `Ridge` are re-evaluated under this expanded feature set.

---

## Results

### Linear Models — Test Set Performance

**US Subset:**

| Model | Test RMSE | Test MAE | Test R² | CV RMSE (mean) | CV RMSE (std) |
|-------|-----------|----------|---------|----------------|--------------|
| LinearRegression | 15,327 | 6,018 | 0.431 | **10,109** | 1,452 |
| Ridge | 15,219 | 5,988 | 0.439 | 10,126 | 1,446 |

**Best by CV RMSE (US): LinearRegression**

**Canada Subset:**

| Model | Test RMSE | Test MAE | Test R² | CV RMSE (mean) | CV RMSE (std) |
|-------|-----------|----------|---------|----------------|--------------|
| Ridge | 13,695 | 6,836 | 0.557 | **16,046** | 4,461 |
| LinearRegression | 13,710 | 6,856 | 0.556 | 16,061 | 4,441 |

**Best by CV RMSE (CA): Ridge**

### Key Observations

- In the US subset, plain linear regression achieves a marginally lower cross-validated RMSE, suggesting regularisation provides little additional benefit at `alpha=1.0` given the data scale.
- In the Canadian subset, Ridge outperforms linear regression in both test and CV metrics, indicating that mild regularisation helps manage the higher variance of the CA market.
- The CA model shows substantially higher CV RMSE standard deviation (4,461 vs. 1,452), reflecting that the Canadian market is less stable and harder to generalise across folds.
- Polynomial feature engineering (degree 2) with Ridge further reduced test RMSE and improved R² for both countries by capturing non-linear interactions between mileage, year, and engine size.

---

## Dependencies

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

| Library | Purpose |
|---------|---------|
| `numpy` | Numerical computation |
| `pandas` | Data loading, filtering, sampling |
| `matplotlib` / `seaborn` | Visualisation |
| `scipy.stats` | Statistical analysis (skewness, kurtosis) |
| `sklearn` | Preprocessing, modelling, cross-validation, metrics |

Python version: **3.8+** recommended.

---

## How to Run

1. Download the dataset from Kaggle ("Used Cars Listings for US & Canada") and place `used_cars_us.csv` and `used_cars_ca.csv` in your working directory.
2. Open the notebook or the submitted PDF for full reproducibility.
3. Update the file path constants at the top of the data loading cell to point to your local CSV files.
4. Run all cells sequentially.

---

## References

1. Dataset alternatives explored during dataset selection phase.
2. Kaggle — "Used Cars Listings for US & Canada" dataset.
3. Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. O'Reilly.
4. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
5. McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference*.
6. Zwillinger, D., & Kokoska, S. (2000). *CRC Standard Probability and Statistics Tables and Formulae*. Chapman & Hall.
7. Scikit-learn documentation — `OneHotEncoder`, `ColumnTransformer`.
8. Scikit-learn documentation — `Pipeline`, cross-validation best practices.

---

*Submitted as part of the Data Science Mid-Term Assessment — January 2026.*
