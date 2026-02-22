"""
House Price Prediction - Kaggle Competition
Advanced Regression Ensemble Approach
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.impute import SimpleImputer
import xgboost as xgb
import lightgbm as lgb
from scipy.special import boxcox1p
from scipy.stats import skew
import os


def load_data(data_path='.'):
    """Load train and test datasets"""
    train = pd.read_csv(os.path.join(data_path, 'train.csv'))
    test = pd.read_csv(os.path.join(data_path, 'test.csv'))
    test_ids = test['Id']

    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")

    return train, test, test_ids


def remove_outliers(df):
    """Remove outliers based on exploratory data analysis"""
    # Remove houses with large living area but low price
    df = df.drop(df[(df['GrLivArea'] > 4000) & (df['SalePrice'] < 300000)].index)
    # Remove houses with very large basement
    df = df.drop(df[(df['TotalBsmtSF'] > 6000)].index)

    print(f"Removed {1460 - len(df)} outliers")
    return df


def handle_missing_values(df):
    """Handle missing values with domain knowledge"""

    # Features where NA means 'None' or absence
    none_cols = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
                 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
                 'BsmtFinType2', 'MasVnrType']

    for col in none_cols:
        if col in df.columns:
            df[col] = df[col].fillna('None')

    # Features where NA means 0
    zero_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars', 'MasVnrArea',
                 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                 'BsmtFullBath', 'BsmtHalfBath']

    for col in zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # LotFrontage: fill with neighborhood median
    if 'LotFrontage' in df.columns:
        df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
            lambda x: x.fillna(x.median()))

    # Fill remaining missing values
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == 'object':
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())

    return df


def create_features(df):
    """Engineer new features"""

    # Total square footage
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']

    # Total bathrooms
    df['TotalBath'] = df['FullBath'] + 0.5 * df['HalfBath'] + \
                      df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']

    # Total porch area
    df['TotalPorchSF'] = df['OpenPorchSF'] + df['EnclosedPorch'] + \
                         df['3SsnPorch'] + df['ScreenPorch']

    # Age features
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']
    df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']
    df['IsRemodeled'] = (df['YearRemodAdd'] != df['YearBuilt']).astype(int)

    # Quality interactions
    df['OverallScore'] = df['OverallQual'] * df['OverallCond']
    df['GarageScore'] = df['GarageArea'] * df['GarageCars']
    df['QualArea'] = df['OverallQual'] * df['GrLivArea']
    df['QualBath'] = df['OverallQual'] * df['TotalBath']

    # Binary features
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)
    df['Has2ndFloor'] = (df['2ndFlrSF'] > 0).astype(int)
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
    df['HasBsmt'] = (df['TotalBsmtSF'] > 0).astype(int)
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)

    # Price category based on quality
    df['PriceCategory'] = pd.cut(df['OverallQual'], bins=3, labels=[0, 1, 2])

    return df


def encode_features(train_df, test_df):
    """Encode categorical features"""

    n_train = len(train_df)
    combined = pd.concat([train_df, test_df], sort=False).reset_index(drop=True)

    # Ordinal encoding for quality features
    quality_map = {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
    quality_none_map = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}

    ordinal_mappings = {
        'ExterQual': quality_map,
        'ExterCond': quality_map,
        'BsmtQual': quality_none_map,
        'BsmtCond': quality_none_map,
        'BsmtExposure': {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4},
        'HeatingQC': quality_map,
        'KitchenQual': quality_map,
        'FireplaceQu': quality_none_map,
        'GarageQual': quality_none_map,
        'GarageCond': quality_none_map,
        'PoolQC': {'None': 0, 'Fa': 1, 'TA': 2, 'Gd': 3, 'Ex': 4},
        'Fence': {'None': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4}
    }

    for col, mapping in ordinal_mappings.items():
        if col in combined.columns:
            combined[col] = combined[col].map(mapping)

    # One-hot encoding for remaining categoricals
    categorical_cols = combined.select_dtypes(include=['object']).columns
    combined = pd.get_dummies(combined, columns=categorical_cols, drop_first=True)

    # Split back
    train_df = combined[:n_train]
    test_df = combined[n_train:]

    return train_df, test_df


def fix_skewness(train_df, test_df, target_col='SalePrice'):
    """Apply Box-Cox transformation to skewed features"""

    if target_col in train_df.columns:
        y_train = train_df[target_col].copy()
        train_df = train_df.drop(columns=[target_col])
    else:
        y_train = None

    n_train = len(train_df)
    combined = pd.concat([train_df, test_df], sort=False).reset_index(drop=True)

    # Get numeric features
    numeric_feats = combined.select_dtypes(include=[np.number]).columns

    # Calculate skewness
    skewed_feats = combined[numeric_feats].apply(
        lambda x: skew(x.dropna()) if len(x.dropna()) > 0 else 0
    ).sort_values(ascending=False)

    high_skew = skewed_feats[abs(skewed_feats) > 0.5]
    print(f"Fixing {len(high_skew)} skewed features")

    # Box-Cox transformation
    for feat in high_skew.index:
        combined[feat] = boxcox1p(combined[feat], 0.15)

    # Split back
    train_df = combined[:n_train]
    test_df = combined[n_train:]

    if y_train is not None:
        train_df[target_col] = y_train

    return train_df, test_df


class WeightedEnsemble(BaseEstimator, RegressorMixin):
    """Weighted ensemble of multiple models"""

    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights

    def fit(self, X, y):
        """Train all models"""
        for model in self.models:
            model.fit(X, y)
        return self

    def predict(self, X):
        """Weighted prediction"""
        predictions = np.column_stack([model.predict(X) for model in self.models])

        if self.weights is None:
            return predictions.mean(axis=1)
        else:
            return np.dot(predictions, self.weights)


def optimize_weights(models, X, y, cv=5):
    """Find optimal weights based on cross-validation performance"""

    scores = []
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)

    for i, model in enumerate(models):
        cv_scores = cross_val_score(
            model, X, y, cv=kfold, scoring='neg_mean_squared_error'
        )
        rmse = np.sqrt(-cv_scores.mean())
        scores.append(rmse)
        print(f"Model {i+1} CV RMSE: {rmse:.5f}")

    # Inverse RMSE weighting
    scores = np.array(scores)
    inverse_scores = 1 / scores
    weights = inverse_scores / inverse_scores.sum()

    return weights


def build_models():
    """Build ensemble of models"""

    models = [
        Ridge(alpha=10.0, random_state=42),
        Lasso(alpha=0.0005, max_iter=10000, random_state=42),
        ElasticNet(alpha=0.0005, l1_ratio=0.9, max_iter=10000, random_state=42),
        xgb.XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=42,
            n_jobs=-1
        ),
        lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        ),
        GradientBoostingRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    ]

    return models


def main():
    """Main execution pipeline"""

    print("="*80)
    print("House Price Prediction - Kaggle Competition")
    print("="*80)

    # Load data
    print("\n1. Loading data...")
    train, test, test_ids = load_data()

    # Preprocessing
    print("\n2. Preprocessing...")
    train = remove_outliers(train)
    train = handle_missing_values(train)
    test = handle_missing_values(test)

    # Separate target
    y_train = np.log1p(train['SalePrice'])
    train = train.drop(['Id', 'SalePrice'], axis=1)
    test = test.drop(['Id'], axis=1)

    # Feature engineering
    print("\n3. Feature engineering...")
    train = create_features(train)
    test = create_features(test)

    # Encoding
    print("\n4. Encoding features...")
    train, test = encode_features(train, test)

    # Fix skewness
    print("\n5. Fixing skewness...")
    y_train = y_train.reset_index(drop=True)
    train = train.reset_index(drop=True)
    train['SalePrice'] = y_train
    train, test = fix_skewness(train, test)

    # Prepare final datasets
    y_train = train['SalePrice'].values
    X_train = train.drop(['SalePrice'], axis=1).values.astype(float)
    X_test = test.values.astype(float)

    # Handle any remaining NaN
    if np.isnan(X_train).any() or np.isnan(X_test).any():
        imputer = SimpleImputer(strategy='median')
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

    print(f"\nFinal shapes - X_train: {X_train.shape}, X_test: {X_test.shape}")

    # Build models
    print("\n6. Building ensemble models...")
    models = build_models()

    # Optimize weights
    print("\n7. Training and optimizing ensemble weights...")
    weights = optimize_weights(models, X_train, y_train, cv=5)

    print("\nOptimized weights:")
    for i, w in enumerate(weights):
        print(f"  Model {i+1}: {w:.4f}")

    # Train final ensemble
    print("\n8. Training final ensemble...")
    ensemble = WeightedEnsemble(models, weights)
    ensemble.fit(X_train, y_train)

    # Generate predictions
    print("\n9. Generating predictions...")
    predictions = ensemble.predict(X_test)
    predictions = np.expm1(predictions)  # Reverse log transform

    # Create submission
    submission = pd.DataFrame({
        'Id': test_ids,
        'SalePrice': predictions
    })

    submission.to_csv('submission.csv', index=False)

    print("\n" + "="*80)
    print("COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"\nSubmission saved: submission.csv")
    print(f"Predictions: {len(predictions)}")
    print(f"Price range: ${predictions.min():.2f} - ${predictions.max():.2f}")
    print(f"Mean price: ${predictions.mean():.2f}")
    print("\nReady for Kaggle submission!")


if __name__ == "__main__":
    main()
