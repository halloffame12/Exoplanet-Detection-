"""
Exoplanet Classification Model

This module implements the XGBoost classifier for exoplanet detection
with hyperparameter tuning, evaluation, and interpretability features.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import shap
import joblib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yaml
from loguru import logger
from typing import Dict, List, Tuple, Optional, Any
import os


class ExoplanetClassifier:
    """XGBoost classifier for exoplanet detection."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the classifier with configuration."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.model = None
        self.feature_names = None
        self.label_encoder = None
        self.is_trained = False
        
        # Create logs directory
        os.makedirs(self.config['storage']['logs_dir'], exist_ok=True)
        
        logger.add(
            f"{self.config['storage']['logs_dir']}/app.log",
            rotation="500 MB",
            level=self.config['app']['logging_level']
        )
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_val: pd.DataFrame = None, y_val: pd.Series = None,
              tune_hyperparameters: bool = False) -> Dict[str, Any]:
        """
        Train the XGBoost classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            tune_hyperparameters: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary with training results and metrics
        """
        logger.info("Starting model training...")
        
        # Store feature names
        self.feature_names = X_train.columns.tolist()
        
        # Initialize model with default parameters
        default_params = self.config['model']['default_params'].copy()
        self.model = xgb.XGBClassifier(**default_params)
        
        # Hyperparameter tuning if requested
        if tune_hyperparameters:
            logger.info("Performing hyperparameter tuning...")
            self._tune_hyperparameters(X_train, y_train)
        
        # Train the model
        if X_val is not None and y_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train)
        
        self.is_trained = True
        
        # Calculate metrics
        y_pred = self.model.predict(X_train)
        metrics = self._calculate_metrics(y_train, y_pred)
        
        logger.info(f"Model training completed. Accuracy: {metrics['accuracy']:.4f}")
        return metrics
    
    def _tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Perform hyperparameter tuning using GridSearchCV."""
        param_grid = self.config['model']['hyperparameter_tuning']
        
        # Limit samples for efficiency
        max_samples = self.config['model']['hyperparameter_tuning']['max_samples']
        if len(X_train) > max_samples:
            indices = np.random.choice(len(X_train), max_samples, replace=False)
            X_sample = X_train.iloc[indices]
            y_sample = y_train.iloc[indices]
        else:
            X_sample = X_train
            y_sample = y_train
        
        # Remove max_samples from param_grid
        param_grid = {k: v for k, v in param_grid.items() if k != 'max_samples'}
        cv_folds = param_grid.pop('cv_folds', 5)
        
        # Perform grid search
        grid_search = GridSearchCV(
            xgb.XGBClassifier(random_state=self.config['app']['random_state']),
            param_grid,
            cv=cv_folds,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_sample, y_sample)
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate classification metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict_proba(X)
    
    def explain(self, X: pd.DataFrame, max_display: int = 10) -> Dict[str, Any]:
        """
        Generate SHAP explanations for model predictions.
        
        Args:
            X: Feature matrix to explain
            max_display: Maximum number of features to display
            
        Returns:
            Dictionary with SHAP explanations
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before generating explanations")
        
        try:
            # Create SHAP explainer
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X)
            
            # Calculate feature importance
            feature_importance = np.abs(shap_values).mean(0)
            feature_importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            return {
                'shap_values': shap_values,
                'feature_importance': feature_importance_df.head(max_display),
                'explainer': explainer
            }
            
        except Exception as e:
            logger.error(f"Error generating SHAP explanations: {e}")
            return {}
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def get_confusion_matrix(self, y_true: pd.Series, y_pred: np.ndarray) -> np.ndarray:
        """Get confusion matrix for predictions."""
        return confusion_matrix(y_true, y_pred)
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Dict[str, float]:
        """Perform cross-validation on the model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before cross-validation")
        
        cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        
        return {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores.tolist()
        }
    
    def save_model(self, filename: str = None) -> str:
        """Save the trained model to disk."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        if filename is None:
            filename = self.config['storage']['model_file']
        
        # Save model and metadata
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'label_encoder': self.label_encoder,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filename)
        logger.info(f"Model saved to {filename}")
        return filename
    
    def load_model(self, filename: str = None) -> bool:
        """Load a trained model from disk."""
        if filename is None:
            filename = self.config['storage']['model_file']
        
        try:
            model_data = joblib.load(filename)
            self.model = model_data['model']
            self.feature_names = model_data['feature_names']
            self.label_encoder = model_data['label_encoder']
            self.is_trained = model_data['is_trained']
            
            logger.info(f"Model loaded from {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def retrain(self, X_new: pd.DataFrame, y_new: pd.Series) -> Dict[str, Any]:
        """Retrain the model with new data."""
        if not self.is_trained:
            raise ValueError("Model must be trained before retraining")
        
        logger.info("Retraining model with new data...")
        
        # Combine with existing data (if available)
        # For simplicity, we'll retrain from scratch with new data
        # In practice, you might want to implement incremental learning
        
        self.model.fit(X_new, y_new)
        
        # Calculate metrics
        y_pred = self.model.predict(X_new)
        metrics = self._calculate_metrics(y_new, y_pred)
        
        logger.info(f"Model retraining completed. Accuracy: {metrics['accuracy']:.4f}")
        return metrics
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get a summary of the trained model."""
        if not self.is_trained:
            return {"status": "Model not trained"}
        
        return {
            "status": "Model trained",
            "n_features": len(self.feature_names),
            "feature_names": self.feature_names,
            "model_params": self.model.get_params(),
            "n_estimators": self.model.n_estimators,
            "learning_rate": self.model.learning_rate,
            "max_depth": self.model.max_depth
        }


def create_visualization_plots(y_true: pd.Series, y_pred: np.ndarray, 
                             feature_importance: pd.DataFrame = None,
                             confusion_matrix: np.ndarray = None) -> Dict[str, go.Figure]:
    """
    Create visualization plots for model evaluation.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        feature_importance: Feature importance DataFrame
        confusion_matrix: Confusion matrix
        
    Returns:
        Dictionary with Plotly figures
    """
    figures = {}
    
    # Confusion Matrix
    if confusion_matrix is not None:
        fig_cm = go.Figure(data=go.Heatmap(
            z=confusion_matrix,
            colorscale='Viridis',
            showscale=True
        ))
        fig_cm.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            width=600,
            height=500
        )
        figures['confusion_matrix'] = fig_cm
    
    # Feature Importance
    if feature_importance is not None:
        fig_importance = px.bar(
            feature_importance.head(10),
            x='importance',
            y='feature',
            orientation='h',
            title="Top 10 Feature Importance",
            color='importance',
            color_continuous_scale='viridis'
        )
        fig_importance.update_layout(
            width=800,
            height=600,
            yaxis={'categoryorder': 'total ascending'}
        )
        figures['feature_importance'] = fig_importance
    
    # Class Distribution
    class_counts = pd.Series(y_true).value_counts()
    fig_dist = px.pie(
        values=class_counts.values,
        names=class_counts.index,
        title="Class Distribution"
    )
    fig_dist.update_layout(width=600, height=500)
    figures['class_distribution'] = fig_dist
    
    # Prediction Confidence (if probabilities available)
    # This would require predict_proba output
    # For now, we'll create a placeholder
    fig_confidence = go.Figure()
    fig_confidence.add_trace(go.Bar(
        x=['Confirmed', 'Candidate', 'False Positive'],
        y=[0.7, 0.2, 0.1],  # Placeholder values
        name='Prediction Confidence'
    ))
    fig_confidence.update_layout(
        title="Average Prediction Confidence by Class",
        width=600,
        height=400
    )
    figures['prediction_confidence'] = fig_confidence
    
    return figures


def check_data_drift(X_original: pd.DataFrame, X_new: pd.DataFrame) -> Dict[str, Any]:
    """
    Check for data drift using Kolmogorov-Smirnov test.
    
    Args:
        X_original: Original feature matrix
        X_new: New feature matrix
        
    Returns:
        Dictionary with drift detection results
    """
    drift_results = {}
    
    for column in X_original.columns:
        if column in X_new.columns:
            # Remove NaN values for the test
            orig_clean = X_original[column].dropna()
            new_clean = X_new[column].dropna()
            
            if len(orig_clean) > 0 and len(new_clean) > 0:
                # Perform KS test
                statistic, p_value = stats.ks_2samp(orig_clean, new_clean)
                
                drift_results[column] = {
                    'ks_statistic': statistic,
                    'p_value': p_value,
                    'drift_detected': p_value < 0.05,  # Significance level
                    'severity': 'high' if p_value < 0.01 else 'medium' if p_value < 0.05 else 'low'
                }
    
    return drift_results

