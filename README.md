# House Price Prediction Model

Machine learning model for predicting house prices using ensemble regression techniques.

## Overview

This project implements an ensemble regression model that combines multiple algorithms to predict house sale prices based on various property features.

## Features

- **Data Preprocessing**: Intelligent handling of missing values and outlier detection
- **Feature Engineering**: Creation of 17+ engineered features from raw data
- **Ensemble Learning**: Combines 6 different regression models:
  - Ridge Regression
  - Lasso Regression
  - ElasticNet
  - XGBoost
  - LightGBM
  - Gradient Boosting

## Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the model:

```bash
python house_price_prediction.py
```

The script will:
1. Load and preprocess the data
2. Engineer features
3. Train the ensemble models
4. Generate predictions

## Model Architecture

### Preprocessing
- Domain-knowledge based outlier removal
- Context-aware missing value imputation
- Log transformation of target variable
- Box-Cox transformation for skewed features

### Feature Engineering
- **Total Square Footage**: Combined area metrics
- **Total Bathrooms**: Weighted bathroom count
- **Quality Interactions**: Quality × Area features
- **Age Features**: House age and remodeling age
- **Binary Indicators**: Pool, garage, basement presence

### Ensemble Strategy
- 5-fold cross-validation for each model
- Weighted averaging based on inverse RMSE
- Models trained independently and combined

## Requirements

- Python 3.8+
- numpy
- pandas
- scikit-learn
- xgboost
- lightgbm
- scipy

See `requirements.txt` for specific versions.

## Project Structure

```
.
├── house_price_prediction.py   # Main model implementation
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Technical Details

### Data Processing
- Missing values handled based on feature type and context
- Outliers removed using domain knowledge thresholds
- Skewed features normalized using Box-Cox transformation

### Model Training
- Each model trained on log-transformed target
- Cross-validation used to determine ensemble weights
- Final predictions averaged using optimized weights

### Feature Types
- **Numerical**: Areas, counts, years
- **Categorical**: Quality ratings, property types
- **Engineered**: Ratios, interactions, aggregations

## License

MIT License
