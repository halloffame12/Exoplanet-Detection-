"""
Startup script for the Exoplanet Detection AI Application
"""

import subprocess
import sys
import os

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'streamlit', 'pandas', 'numpy', 'xgboost', 'sklearn',
        'lightkurve', 'plotly', 'shap', 'loguru', 'imblearn',
        'requests', 'yaml'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Install missing packages with:")
        print("   pip install -r requirements.txt")
        return False
    
    return True

def main():
    """Main startup function."""
    print("🌌 Exoplanet Detection AI Application")
    print("=" * 50)
    
    # Check dependencies
    print("🔍 Checking dependencies...")
    if not check_dependencies():
        sys.exit(1)
    
    print("✅ All dependencies are installed!")
    
    # Check if config file exists
    if not os.path.exists("config.yaml"):
        print("❌ Configuration file not found!")
        sys.exit(1)
    
    print("✅ Configuration file found!")
    
    # Create necessary directories
    os.makedirs("logs", exist_ok=True)
    os.makedirs("cache", exist_ok=True)
    print("✅ Directories created!")
    
    # Start Streamlit app
    print("\n🚀 Starting Streamlit application...")
    print("   The app will open in your default web browser.")
    print("   Press Ctrl+C to stop the application.")
    print("=" * 50)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.headless", "false"
        ])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user.")
    except Exception as e:
        print(f"❌ Error starting application: {e}")

if __name__ == "__main__":
    main()
