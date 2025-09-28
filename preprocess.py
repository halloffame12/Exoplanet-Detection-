"""
Exoplanet Data Processing Module

This module handles data downloading, cleaning, preprocessing, and feature engineering
for exoplanet detection using NASA datasets.
"""

import pandas as pd
import numpy as np
import requests
import yaml
from typing import Dict, List, Tuple, Optional, Union
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from lightkurve import search_lightcurve
import lightkurve as lk
from loguru import logger
import os
import time
from scipy import stats


class ExoplanetDataProcessor:
    """Handles exoplanet data processing, cleaning, and feature engineering."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the data processor with configuration."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.scaler = StandardScaler()
        self.imputer = KNNImputer(n_neighbors=self.config['preprocessing']['knn_neighbors'])
        self.label_encoder = LabelEncoder()
        self.smote = SMOTE(random_state=self.config['app']['random_state'])
        
        # Create necessary directories
        os.makedirs(self.config['storage']['cache_dir'], exist_ok=True)
        os.makedirs(self.config['storage']['logs_dir'], exist_ok=True)
        
        logger.add(
            f"{self.config['storage']['logs_dir']}/app.log",
            rotation="500 MB",
            level=self.config['app']['logging_level']
        )
    
    def download_nasa_data(self, mission: str = "kepler", limit: int = 1000) -> pd.DataFrame:
        """
        Download exoplanet data from NASA's Exoplanet Archive.
        
        Args:
            mission: Mission name ('kepler', 'k2', 'tess')
            limit: Maximum number of records to download
            
        Returns:
            DataFrame with exoplanet data
        """
        try:
            table_name = self.config['nasa']['tables'][mission]
            base_url = self.config['nasa']['base_url']
            
            # Construct query
            query = f"""
            SELECT * FROM {table_name}
            WHERE pl_controv_flag = 0
            LIMIT {limit}
            """
            
            params = {
                'query': query,
                'format': 'csv'
            }
            
            logger.info(f"Downloading {mission} data from NASA...")
            response = requests.get(base_url, params=params, timeout=self.config['nasa']['timeout'])
            response.raise_for_status()
            
            # Parse CSV data
            from io import StringIO
            df = pd.read_csv(StringIO(response.text))
            
            logger.info(f"Downloaded {len(df)} records from {mission}")
            return df
            
        except Exception as e:
            logger.error(f"Error downloading NASA data: {e}")
            raise
    
    def process_light_curve(self, target_name: str, mission: str = "Kepler") -> Dict[str, float]:
        """
        Process light curve data to extract features.
        
        Args:
            target_name: Name of the target star
            mission: Mission name ('Kepler', 'K2', 'TESS')
            
        Returns:
            Dictionary with extracted features
        """
        try:
            # Search for light curve data
            search_result = search_lightcurve(target_name, mission=mission)
            
            if len(search_result) == 0:
                logger.warning(f"No light curve data found for {target_name}")
                return {}
            
            # Download and process the first available light curve
            lc = search_result[0].download()
            
            # Remove outliers and normalize
            lc = lc.remove_outliers()
            lc = lc.normalize()
            
            # Extract features
            features = {}
            
            # Basic statistics
            features['lc_mean'] = float(lc.flux.mean())
            features['lc_std'] = float(lc.flux.std())
            features['lc_median'] = float(lc.flux.median())
            
            # Periodogram analysis
            try:
                pg = lc.to_periodogram(method='lombscargle')
                features['period'] = float(pg.period_at_max_power.value)
                features['power_max'] = float(pg.max_power.value)
            except:
                features['period'] = np.nan
                features['power_max'] = np.nan
            
            # Transit-like features
            flux_median = lc.flux.median()
            flux_std = lc.flux.std()
            deep_points = lc.flux < (flux_median - 2 * flux_std)
            
            features['transit_depth'] = float((flux_median - lc.flux.min()) / flux_median)
            features['transit_count'] = int(np.sum(deep_points))
            
            logger.info(f"Extracted {len(features)} features from light curve for {target_name}")
            return features
            
        except Exception as e:
            logger.error(f"Error processing light curve for {target_name}: {e}")
            return {}
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and standardize the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Starting data cleaning...")
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Standardize column names
        df_clean.columns = df_clean.columns.str.lower().str.replace(' ', '_')
        
        # Handle missing values in disposition
        if 'pl_disposition' in df_clean.columns:
            df_clean['pl_disposition'] = df_clean['pl_disposition'].fillna('Unknown')
        
        # Map disposition labels to standardized categories
        disposition_mapping = {
            'CONFIRMED': 'Confirmed',
            'CANDIDATE': 'Candidate',
            'FALSE POSITIVE': 'False Positive',
            'FALSE POSITIVE*': 'False Positive',
            'RETIRED': 'False Positive',
            'UNKNOWN': 'Unknown'
        }
        
        if 'pl_disposition' in df_clean.columns:
            # First map known values, then fill remaining with original values
            df_clean['pl_disposition'] = df_clean['pl_disposition'].map(disposition_mapping).fillna(df_clean['pl_disposition'])
        
        # Remove rows with missing target names
        if 'pl_name' in df_clean.columns:
            df_clean = df_clean.dropna(subset=['pl_name'])
        
        logger.info(f"Data cleaning completed. Shape: {df_clean.shape}")
        return df_clean
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for machine learning.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with prepared features
        """
        logger.info("Preparing features...")
        
        # Select relevant numerical features
        feature_columns = [
            'pl_orbper', 'pl_orbpererr1', 'pl_orbpererr2',
            'pl_trandur', 'pl_trandurerr1', 'pl_trandurerr2',
            'pl_rade', 'pl_radeerr1', 'pl_radeerr2',
            'pl_bmasse', 'pl_bmasseerr1', 'pl_bmasseerr2',
            'pl_ratdor', 'pl_ratdorerr1', 'pl_ratdorerr2',
            'pl_eqt', 'pl_eqterr1', 'pl_eqterr2',
            'st_rad', 'st_raderr1', 'st_raderr2',
            'st_mass', 'st_masserr1', 'st_masserr2',
            'st_teff', 'st_tefferr1', 'st_tefferr2',
            'sy_dist', 'sy_disterr1', 'sy_disterr2'
        ]
        
        # Filter available columns
        available_features = [col for col in feature_columns if col in df.columns]
        
        if len(available_features) == 0:
            logger.warning("No standard features found, using all numerical columns")
            available_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Limit to maximum features
        max_features = self.config['preprocessing']['max_features']
        if len(available_features) > max_features:
            # Select features with least missing values
            missing_counts = df[available_features].isnull().sum()
            available_features = missing_counts.nsmallest(max_features).index.tolist()
        
        # Create feature DataFrame
        feature_df = df[available_features].copy()
        
        # Add derived features
        if 'pl_orbper' in feature_df.columns and 'pl_trandur' in feature_df.columns:
            feature_df['transit_duty_cycle'] = feature_df['pl_trandur'] / feature_df['pl_orbper']
        
        if 'pl_rade' in feature_df.columns and 'st_rad' in feature_df.columns:
            feature_df['radius_ratio'] = feature_df['pl_rade'] / feature_df['st_rad']
        
        if 'pl_bmasse' in feature_df.columns and 'st_mass' in feature_df.columns:
            feature_df['mass_ratio'] = feature_df['pl_bmasse'] / feature_df['st_mass']
        
        logger.info(f"Prepared {len(feature_df.columns)} features")
        return feature_df
    
    def detect_target_variable(self, df: pd.DataFrame) -> str:
        """
        Automatically detect the target variable in the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Name of the target variable column
        """
        # Common target variable names
        target_candidates = [
            'pl_disposition', 'disposition', 'target', 'label', 'class',
            'pl_status', 'status', 'classification', 'category'
        ]
        
        # Check for exact matches first
        for candidate in target_candidates:
            if candidate in df.columns:
                logger.info(f"Found target variable: {candidate}")
                return candidate
        
        # Check for columns with categorical data that might be targets
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            # Check if column has reasonable number of unique values for classification
            unique_count = df[col].nunique()
            if 2 <= unique_count <= 10:  # Reasonable range for classification
                logger.info(f"Detected potential target variable: {col} ({unique_count} unique values)")
                return col
        
        # If no target found, return None
        logger.warning("No target variable detected in the dataset")
        return None
    
    def create_synthetic_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create a synthetic target variable based on data characteristics.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with synthetic target variable
        """
        logger.info("Creating synthetic target variable...")
        
        # Use a combination of features to create realistic labels
        np.random.seed(self.config['app']['random_state'])
        
        # Create probability scores based on data characteristics
        scores = np.zeros(len(df))
        
        # Add scoring based on available features
        if 'pl_rade' in df.columns:
            # Planets with reasonable size (0.5 to 10 Earth radii)
            size_score = np.where(
                (df['pl_rade'] >= 0.5) & (df['pl_rade'] <= 10),
                np.random.normal(0.7, 0.2, len(df)),
                np.random.normal(0.3, 0.2, len(df))
            )
            scores += size_score
        
        if 'pl_orbper' in df.columns:
            # Planets with reasonable orbital period (1 to 1000 days)
            period_score = np.where(
                (df['pl_orbper'] >= 1) & (df['pl_orbper'] <= 1000),
                np.random.normal(0.6, 0.2, len(df)),
                np.random.normal(0.2, 0.2, len(df))
            )
            scores += period_score
        
        if 'pl_trandur' in df.columns:
            # Planets with reasonable transit duration (0.5 to 24 hours)
            duration_score = np.where(
                (df['pl_trandur'] >= 0.5) & (df['pl_trandur'] <= 24),
                np.random.normal(0.5, 0.2, len(df)),
                np.random.normal(0.1, 0.2, len(df))
            )
            scores += duration_score
        
        # Normalize scores to 0-1 range
        scores = (scores - scores.min()) / (scores.max() - scores.min())
        
        # Generate labels based on scores
        labels = []
        for score in scores:
            if score > 0.7:
                labels.append('Confirmed')
            elif score > 0.4:
                labels.append('Candidate')
            else:
                labels.append('False Positive')
        
        df['pl_disposition'] = labels
        
        logger.info(f"Created synthetic target variable with distribution: {pd.Series(labels).value_counts().to_dict()}")
        return df
    
    def handle_imbalance(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Handle class imbalance using SMOTE.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Balanced feature matrix and labels
        """
        logger.info("Handling class imbalance with SMOTE...")
        
        # Check if we have enough samples for SMOTE
        min_samples = min(y.value_counts())
        if min_samples < 2:
            logger.warning("Not enough samples for SMOTE, returning original data")
            return X, y
        
        try:
            X_balanced, y_balanced = self.smote.fit_resample(X, y)
            
            # Convert back to DataFrame/Series
            X_balanced = pd.DataFrame(X_balanced, columns=X.columns)
            y_balanced = pd.Series(y_balanced)
            
            logger.info(f"SMOTE applied. Original shape: {X.shape}, Balanced shape: {X_balanced.shape}")
            return X_balanced, y_balanced
            
        except Exception as e:
            logger.error(f"Error applying SMOTE: {e}")
            return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = None) -> Tuple:
        """
        Split data into training and testing sets.
        
        Args:
            X: Feature matrix
            y: Target labels
            test_size: Proportion of data for testing
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if test_size is None:
            test_size = self.config['preprocessing']['test_size']
        
        random_state = self.config['preprocessing']['random_state']
        
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit transformers and transform data.
        
        Args:
            X: Feature matrix
            y: Target labels (optional)
            
        Returns:
            Transformed feature matrix and labels
        """
        logger.info("Fitting transformers and transforming data...")
        
        # Handle missing values
        X_imputed = pd.DataFrame(
            self.imputer.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_imputed),
            columns=X_imputed.columns,
            index=X_imputed.index
        )
        
        # Encode labels if provided
        y_encoded = None
        if y is not None:
            y_encoded = self.label_encoder.fit_transform(y)
            y_encoded = pd.Series(y_encoded, index=y.index)
        
        logger.info("Data transformation completed")
        return X_scaled, y_encoded
    
    def transform(self, X: pd.DataFrame, y: pd.Series = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Transform data using fitted transformers.
        
        Args:
            X: Feature matrix
            y: Target labels (optional)
            
        Returns:
            Transformed feature matrix and labels
        """
        # Handle missing values
        X_imputed = pd.DataFrame(
            self.imputer.transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.transform(X_imputed),
            columns=X_imputed.columns,
            index=X_imputed.index
        )
        
        # Encode labels if provided
        y_encoded = None
        if y is not None:
            y_encoded = self.label_encoder.transform(y)
            y_encoded = pd.Series(y_encoded, index=y.index)
        
        return X_scaled, y_encoded
    
    def encode_labels(self, y: pd.Series) -> pd.Series:
        """Encode string labels to numerical values."""
        return pd.Series(
            self.label_encoder.fit_transform(y),
            index=y.index
        )
    
    def inverse_transform_labels(self, y_encoded: np.ndarray) -> np.ndarray:
        """Convert encoded labels back to original string labels."""
        return self.label_encoder.inverse_transform(y_encoded)
    
    def ensure_streamlit_compatibility(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure DataFrame is compatible with Streamlit serialization.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Streamlit-compatible DataFrame
        """
        df_compat = df.copy()
        
        # Convert to appropriate data types
        for col in df_compat.columns:
            if df_compat[col].dtype == 'object':
                df_compat[col] = df_compat[col].astype(str)
            elif df_compat[col].dtype in ['int64', 'int32']:
                df_compat[col] = df_compat[col].astype('int64')
            elif df_compat[col].dtype in ['float64', 'float32']:
                df_compat[col] = df_compat[col].astype('float64')
        
        return df_compat
    
    def create_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Create synthetic sample data for testing.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with synthetic data
        """
        logger.info(f"Creating {n_samples} synthetic samples...")
        
        np.random.seed(self.config['app']['random_state'])
        
        # Generate realistic distributions
        data = {
            'pl_name': [f"Sample_Planet_{i:04d}" for i in range(n_samples)],
            'pl_orbper': np.random.lognormal(2.5, 1.0, n_samples),  # Days
            'pl_trandur': np.random.lognormal(0.5, 0.5, n_samples),  # Hours
            'pl_rade': np.random.lognormal(0.5, 0.8, n_samples),     # Earth radii
            'pl_bmasse': np.random.lognormal(1.0, 1.2, n_samples),   # Earth masses
            'pl_ratdor': np.random.lognormal(-2.0, 0.5, n_samples),  # Ratio
            'pl_eqt': np.random.normal(300, 200, n_samples),         # Kelvin
            'st_rad': np.random.lognormal(0.0, 0.3, n_samples),     # Solar radii
            'st_mass': np.random.lognormal(0.0, 0.2, n_samples),    # Solar masses
            'st_teff': np.random.normal(5500, 1000, n_samples),     # Kelvin
            'sy_dist': np.random.lognormal(3.0, 1.0, n_samples),    # Parsecs
        }
        
        # Add some missing values
        for col in ['pl_orbper', 'pl_trandur', 'pl_rade']:
            missing_indices = np.random.choice(n_samples, size=int(0.1 * n_samples), replace=False)
            data[col][missing_indices] = np.nan
        
        df = pd.DataFrame(data)
        
        # Generate probabilistic labels based on features
        # Higher probability of being "Confirmed" for planets with certain characteristics
        confirmed_prob = (
            (df['pl_rade'] > 0.5) & (df['pl_rade'] < 10) &  # Reasonable size
            (df['pl_orbper'] > 1) & (df['pl_orbper'] < 1000) &  # Reasonable period
            (df['pl_trandur'] > 0.5) & (df['pl_trandur'] < 24)  # Reasonable duration
        ).astype(float) * 0.7
        
        # Add some randomness
        confirmed_prob += np.random.normal(0, 0.1, n_samples)
        confirmed_prob = np.clip(confirmed_prob, 0, 1)
        
        # Generate labels with better distribution
        labels = []
        for prob in confirmed_prob:
            if prob > 0.7:
                labels.append('Confirmed')
            elif prob > 0.4:
                labels.append('Candidate')
            else:
                labels.append('False Positive')
        
        df['pl_disposition'] = labels
        
        logger.info(f"Created synthetic dataset with {len(df)} samples")
        return df
    
    def save_training_data(self, df: pd.DataFrame, filename: str = None) -> str:
        """Save training data to disk."""
        if filename is None:
            filename = self.config['storage']['training_data_file']
        
        df.to_csv(filename, index=False)
        logger.info(f"Training data saved to {filename}")
        return filename
    
    def load_training_data(self, filename: str = None) -> pd.DataFrame:
        """Load training data from disk."""
        if filename is None:
            filename = self.config['storage']['training_data_file']
        
        if os.path.exists(filename):
            df = pd.read_csv(filename)
            logger.info(f"Training data loaded from {filename}")
            return df
        else:
            logger.warning(f"Training data file {filename} not found")
            return pd.DataFrame()
