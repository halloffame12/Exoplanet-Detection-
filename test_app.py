"""
Test script for the Exoplanet Detection AI Application
"""

import pandas as pd
import numpy as np
from preprocess import ExoplanetDataProcessor
from model import ExoplanetClassifier

def test_data_processor():
    """Test the data processor functionality."""
    print("Testing ExoplanetDataProcessor...")
    
    try:
        # Initialize processor
        processor = ExoplanetDataProcessor()
        print("✅ Data processor initialized successfully")
        
        # Test sample data creation
        sample_data = processor.create_sample_data(100)
        print(f"✅ Sample data created: {len(sample_data)} records")
        
        # Test data cleaning
        cleaned_data = processor.clean_data(sample_data)
        print(f"✅ Data cleaning completed: {len(cleaned_data)} records")
        
        # Test feature preparation
        feature_data = processor.prepare_features(cleaned_data)
        print(f"✅ Feature preparation completed: {len(feature_data.columns)} features")
        
        # Test data transformation
        if 'pl_disposition' in cleaned_data.columns:
            y = cleaned_data['pl_disposition']
            X_scaled, y_encoded = processor.fit_transform(feature_data, y)
            print(f"✅ Data transformation completed: {X_scaled.shape}")
        
        print("✅ Data processor tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Data processor test failed: {e}")
        return False

def test_classifier():
    """Test the classifier functionality."""
    print("\nTesting ExoplanetClassifier...")
    
    try:
        # Initialize classifier
        classifier = ExoplanetClassifier()
        print("✅ Classifier initialized successfully")
        
        # Create sample data for training
        processor = ExoplanetDataProcessor()
        sample_data = processor.create_sample_data(200)
        cleaned_data = processor.clean_data(sample_data)
        feature_data = processor.prepare_features(cleaned_data)
        
        if 'pl_disposition' in cleaned_data.columns:
            y = cleaned_data['pl_disposition']
            X_scaled, y_encoded = processor.fit_transform(feature_data, y)
            
            # Test model training
            metrics = classifier.train(X_scaled, y_encoded)
            print(f"✅ Model training completed: Accuracy = {metrics['accuracy']:.3f}")
            
            # Test predictions
            predictions = classifier.predict(X_scaled[:10])
            print(f"✅ Predictions generated: {len(predictions)} predictions")
            
            # Test feature importance
            importance = classifier.get_feature_importance()
            print(f"✅ Feature importance calculated: {len(importance)} features")
        
        print("✅ Classifier tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Classifier test failed: {e}")
        return False

def test_integration():
    """Test the integration between components."""
    print("\nTesting integration...")
    
    try:
        # Create a complete pipeline
        processor = ExoplanetDataProcessor()
        classifier = ExoplanetClassifier()
        
        # Generate and process data
        sample_data = processor.create_sample_data(300)
        cleaned_data = processor.clean_data(sample_data)
        feature_data = processor.prepare_features(cleaned_data)
        
        if 'pl_disposition' in cleaned_data.columns:
            y = cleaned_data['pl_disposition']
            X_scaled, y_encoded = processor.fit_transform(feature_data, y)
            
            # Handle imbalance
            X_balanced, y_balanced = processor.handle_imbalance(X_scaled, y_encoded)
            
            # Split data
            X_train, X_test, y_train, y_test = processor.split_data(X_balanced, y_balanced)
            
            # Train model
            metrics = classifier.train(X_train, y_train, X_test, y_test)
            
            # Test predictions
            train_pred = classifier.predict(X_train)
            test_pred = classifier.predict(X_test)
            
            print(f"✅ Integration test completed:")
            print(f"   - Training accuracy: {metrics['accuracy']:.3f}")
            print(f"   - Training samples: {len(X_train)}")
            print(f"   - Test samples: {len(X_test)}")
        
        print("✅ Integration tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Starting Exoplanet Detection AI Application Tests\n")
    
    tests = [
        test_data_processor,
        test_classifier,
        test_integration
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Application is ready to use.")
        print("\nTo run the Streamlit app, use:")
        print("streamlit run app.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")

if __name__ == "__main__":
    main()

