"""
Demonstration script for the Exoplanet Detection AI Application
"""

import pandas as pd
import numpy as np
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

def demo_data_processing():
    """Demonstrate data processing capabilities."""
    print("🌌 Exoplanet Detection AI - Data Processing Demo")
    print("=" * 50)
    
    try:
        from preprocess import ExoplanetDataProcessor
        
        # Initialize processor
        processor = ExoplanetDataProcessor()
        print("✅ Data processor initialized")
        
        # Create sample data
        print("\n📊 Creating sample exoplanet data...")
        sample_data = processor.create_sample_data(100)
        print(f"   Created {len(sample_data)} sample records")
        print(f"   Columns: {list(sample_data.columns)}")
        
        # Show data preview
        print("\n📋 Data Preview:")
        print(sample_data.head(3).to_string())
        
        # Clean data
        print("\n🧹 Cleaning data...")
        cleaned_data = processor.clean_data(sample_data)
        print(f"   Cleaned data shape: {cleaned_data.shape}")
        
        # Prepare features
        print("\n⚙️ Preparing features...")
        feature_data = processor.prepare_features(cleaned_data)
        print(f"   Features prepared: {len(feature_data.columns)}")
        print(f"   Feature names: {list(feature_data.columns)}")
        
        # Show class distribution
        if 'pl_disposition' in cleaned_data.columns:
            class_dist = cleaned_data['pl_disposition'].value_counts()
            print(f"\n📈 Class Distribution:")
            for class_name, count in class_dist.items():
                print(f"   {class_name}: {count}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in data processing demo: {e}")
        return False

def demo_model_training():
    """Demonstrate model training capabilities."""
    print("\n🤖 Exoplanet Detection AI - Model Training Demo")
    print("=" * 50)
    
    try:
        from preprocess import ExoplanetDataProcessor
        from model import ExoplanetClassifier
        
        # Initialize components
        processor = ExoplanetDataProcessor()
        classifier = ExoplanetClassifier()
        print("✅ Components initialized")
        
        # Create and process data
        print("\n📊 Creating training data...")
        sample_data = processor.create_sample_data(200)
        cleaned_data = processor.clean_data(sample_data)
        feature_data = processor.prepare_features(cleaned_data)
        
        if 'pl_disposition' not in cleaned_data.columns:
            print("❌ No target variable found")
            return False
        
        # Transform data
        print("\n🔄 Transforming data...")
        y = cleaned_data['pl_disposition']
        X_scaled, y_encoded = processor.fit_transform(feature_data, y)
        print(f"   Transformed data shape: {X_scaled.shape}")
        
        # Handle class imbalance
        print("\n⚖️ Handling class imbalance...")
        X_balanced, y_balanced = processor.handle_imbalance(X_scaled, y_encoded)
        print(f"   Balanced data shape: {X_balanced.shape}")
        
        # Split data
        print("\n✂️ Splitting data...")
        X_train, X_test, y_train, y_test = processor.split_data(X_balanced, y_balanced)
        print(f"   Training set: {X_train.shape}")
        print(f"   Test set: {X_test.shape}")
        
        # Train model
        print("\n🚀 Training XGBoost model...")
        metrics = classifier.train(X_train, y_train, X_test, y_test)
        print(f"   Training completed!")
        print(f"   Accuracy: {metrics['accuracy']:.3f}")
        print(f"   Precision: {metrics['precision']:.3f}")
        print(f"   Recall: {metrics['recall']:.3f}")
        print(f"   F1-Score: {metrics['f1_score']:.3f}")
        
        # Show feature importance
        print("\n📊 Feature Importance (Top 5):")
        importance = classifier.get_feature_importance()
        for i, (_, row) in enumerate(importance.head(5).iterrows()):
            print(f"   {i+1}. {row['feature']}: {row['importance']:.3f}")
        
        # Make predictions
        print("\n🔮 Making predictions...")
        predictions = classifier.predict(X_test[:5])
        probabilities = classifier.predict_proba(X_test[:5])
        print(f"   Sample predictions: {predictions[:3]}")
        print(f"   Sample probabilities: {np.max(probabilities[:3], axis=1)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in model training demo: {e}")
        return False

def main():
    """Run the complete demonstration."""
    print("🌌 Exoplanet Detection AI Application Demo")
    print("=" * 60)
    print("This demo shows the core functionality of the application.")
    print("The full web interface can be accessed by running: streamlit run app.py")
    print("=" * 60)
    
    # Run demos
    success1 = demo_data_processing()
    success2 = demo_model_training()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("🎉 Demo completed successfully!")
        print("\n📋 Application Features:")
        print("   ✅ Data downloading from NASA archives")
        print("   ✅ Data cleaning and preprocessing")
        print("   ✅ Feature engineering and selection")
        print("   ✅ XGBoost model training")
        print("   ✅ Hyperparameter tuning")
        print("   ✅ Model evaluation and metrics")
        print("   ✅ SHAP explanations")
        print("   ✅ Streamlit web interface")
        print("   ✅ Interactive visualizations")
        print("   ✅ Model persistence")
        
        print("\n🚀 To run the full application:")
        print("   streamlit run app.py")
        
    else:
        print("⚠️ Demo encountered some issues.")
        print("Please check the error messages above.")

if __name__ == "__main__":
    main()

