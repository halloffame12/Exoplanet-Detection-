"""
Exoplanet Detection AI Application - Modern UI Version

A comprehensive Streamlit web interface for exoplanet detection using
NASA datasets and XGBoost machine learning with modern UI design.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yaml
import os
import time
from typing import Dict, List, Tuple, Optional
import io
import base64

# Import our custom modules
from preprocess import ExoplanetDataProcessor
from model import ExoplanetClassifier, create_visualization_plots, check_data_drift

# Page configuration with modern theme
st.set_page_config(
    page_title="🌌 Exoplanet Detection AI",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo/exoplanet-ai',
        'Report a bug': 'https://github.com/your-repo/exoplanet-ai/issues',
        'About': "Exoplanet Detection AI - Discover new worlds with machine learning!"
    }
)

# Modern CSS with animations and gradients
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&display=swap');
    
    /* Global Styles */
    .main {
        padding-top: 2rem;
        background: linear-gradient(135deg, #0c0c0c 0%, #1a1a2e 50%, #16213e 100%);
        min-height: 100vh;
    }
    
    /* Clean Animated Background */
    body {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 25%, #16213e 50%, #0f3460 75%, #0c0c0c 100%);
        background-size: 300% 300%;
        animation: gradientShift 20s ease infinite;
        min-height: 100vh;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Clean Header with Subtle Effects */
    .main-header {
        background: linear-gradient(135deg, #00d4ff 0%, #667eea 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-family: 'Orbitron', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 3rem;
        animation: fadeInUp 1s ease-out;
        text-shadow: 0 0 30px rgba(0, 212, 255, 0.3);
        position: relative;
        letter-spacing: 2px;
    }
    
    .main-header::before {
        content: '🌌';
        position: absolute;
        left: -60px;
        top: 50%;
        transform: translateY(-50%);
        font-size: 2.5rem;
        animation: float 3s ease-in-out infinite;
    }
    
    .main-header::after {
        content: '✨';
        position: absolute;
        right: -60px;
        top: 50%;
        transform: translateY(-50%);
        font-size: 2.5rem;
        animation: float 3s ease-in-out infinite reverse;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(-50%) translateY(0px); }
        50% { transform: translateY(-50%) translateY(-10px); }
    }
    
    @keyframes glow {
        from { text-shadow: 0 0 20px rgba(0, 212, 255, 0.5), 0 0 30px rgba(102, 126, 234, 0.3); }
        to { text-shadow: 0 0 30px rgba(0, 212, 255, 0.8), 0 0 40px rgba(102, 126, 234, 0.6), 0 0 50px rgba(240, 147, 251, 0.4); }
    }
    
    @keyframes rotate {
        from { transform: translateY(-50%) rotate(0deg); }
        to { transform: translateY(-50%) rotate(360deg); }
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Clean Modern Cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.08) 0%, rgba(102, 126, 234, 0.08) 50%, rgba(240, 147, 251, 0.08) 100%);
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid rgba(0, 212, 255, 0.2);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1), 0 2px 8px rgba(0, 212, 255, 0.1);
        transition: all 0.3s ease;
        margin: 1rem 0;
        position: relative;
        backdrop-filter: blur(10px);
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0, 212, 255, 0.2), 0 4px 12px rgba(102, 126, 234, 0.15);
        border: 1px solid rgba(0, 212, 255, 0.4);
    }
    
    .feature-card {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.08) 0%, rgba(102, 126, 234, 0.08) 50%, rgba(240, 147, 251, 0.08) 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(0, 212, 255, 0.2);
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
        transition: all 0.3s ease;
        margin: 0.5rem 0;
        backdrop-filter: blur(8px);
    }
    
    .feature-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 4px 20px rgba(0, 212, 255, 0.15);
        border: 1px solid rgba(0, 212, 255, 0.3);
    }
    
    /* Status Indicators */
    .status-success {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 25px;
        font-weight: 600;
        display: inline-block;
        animation: pulse 2s infinite;
    }
    
    .status-warning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 25px;
        font-weight: 600;
        display: inline-block;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    /* Clean Modern Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #667eea 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 212, 255, 0.4);
        background: linear-gradient(135deg, #00b8e6 0%, #5a67d8 100%);
    }
    
    .stButton > button:active {
        transform: translateY(0px);
        box-shadow: 0 2px 10px rgba(0, 212, 255, 0.3);
    }
    
    /* Special Action Buttons */
    .action-button {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(240, 147, 251, 0.3);
    }
    
    .action-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(240, 147, 251, 0.4);
        background: linear-gradient(135deg, #e085f0 0%, #e74c3c 100%);
    }
    
    /* Clean Typography */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        color: #ffffff;
        margin-bottom: 1rem;
    }
    
    p, span, div {
        font-family: 'Inter', sans-serif;
        color: #e2e8f0;
        line-height: 1.6;
    }
    
    /* Clean Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, rgba(0, 212, 255, 0.1) 0%, rgba(102, 126, 234, 0.1) 100%);
        border-right: 1px solid rgba(0, 212, 255, 0.2);
    }
    
    /* Clean Form Elements */
    .stSelectbox > div > div {
        background: rgba(0, 212, 255, 0.05);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 8px;
    }
    
    .stTextInput > div > div > input {
        background: rgba(0, 212, 255, 0.05);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 8px;
        color: #ffffff;
    }
    
    .stNumberInput > div > div > input {
        background: rgba(0, 212, 255, 0.05);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 8px;
        color: #ffffff;
    }
    
    /* Sidebar Styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Data Tables */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    
    /* Progress Bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Success/Error Messages */
    .success-message {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        border: none;
        margin: 1rem 0;
        animation: slideIn 0.5s ease-out;
    }
    
    .error-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        border: none;
        margin: 1rem 0;
        animation: slideIn 0.5s ease-out;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateX(-20px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    /* Feature Cards */
    .feature-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
        border-left: 4px solid #667eea;
    }
    
    .feature-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    
    /* Loading Animation */
    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid #f3f3f3;
        border-top: 3px solid #667eea;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = ExoplanetDataProcessor()
    
    if 'classifier' not in st.session_state:
        st.session_state.classifier = ExoplanetClassifier()
    
    if 'training_data' not in st.session_state:
        st.session_state.training_data = pd.DataFrame()
    
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    
    if 'predictions' not in st.session_state:
        st.session_state.predictions = pd.DataFrame()
    
    if 'feature_importance' not in st.session_state:
        st.session_state.feature_importance = pd.DataFrame()
    
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "home"


def show_home_page():
    """Display the clean and attractive home page."""
    st.markdown('<h1 class="main-header">🌌 Exoplanet Detection AI</h1>', unsafe_allow_html=True)
    
    # Hero section with clean design
    st.markdown("""
    <div style="text-align: center; margin-bottom: 3rem; padding: 2rem; background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(102, 126, 234, 0.05) 100%); border-radius: 16px; border: 1px solid rgba(0, 212, 255, 0.1);">
        <p style="font-size: 1.2rem; color: #e2e8f0; font-family: 'Inter', sans-serif; margin-bottom: 1rem;">
            Discover new worlds using NASA datasets and advanced machine learning
        </p>
        <div style="display: flex; justify-content: center; gap: 1rem; margin-top: 1rem;">
            <span style="color: #00d4ff; font-size: 1.5rem;">🚀</span>
            <span style="color: #f093fb; font-size: 1.5rem;">🌟</span>
            <span style="color: #667eea; font-size: 1.5rem;">✨</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # System status with animated cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        status = "✅ Trained" if st.session_state.model_trained else "❌ Not Trained"
        status_class = "status-success" if st.session_state.model_trained else "status-warning"
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin: 0; color: #333;">🤖 Model Status</h3>
            <div class="{status_class}">{status}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        data_status = "✅ Loaded" if not st.session_state.training_data.empty else "❌ No Data"
        status_class = "status-success" if not st.session_state.training_data.empty else "status-warning"
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin: 0; color: #333;">📊 Data Status</h3>
            <div class="{status_class}">{data_status}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        n_features = len(st.session_state.training_data.columns) if not st.session_state.training_data.empty else 0
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin: 0; color: #333;">🔧 Features</h3>
            <div style="font-size: 2rem; font-weight: bold; color: #667eea;">{n_features}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        n_samples = len(st.session_state.training_data) if not st.session_state.training_data.empty else 0
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin: 0; color: #333;">📈 Samples</h3>
            <div style="font-size: 2rem; font-weight: bold; color: #667eea;">{n_samples}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Quick actions with modern buttons
    st.markdown("### 🚀 Quick Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Generate Sample Data", width='stretch'):
            with st.spinner("Generating sample data..."):
                sample_data = st.session_state.data_processor.create_sample_data(1000)
                st.session_state.training_data = sample_data
                st.success("Sample data generated successfully!")
                st.rerun()
    
    with col2:
        if st.button("🤖 Train Default Model", width='stretch'):
            if not st.session_state.training_data.empty:
                train_default_model()
            else:
                st.warning("Please load data first!")
    
    with col3:
        if st.button("📈 View Analytics", width='stretch'):
            st.session_state.current_page = "analytics"
            st.rerun()
    
    # Data preview with spectacular styling
    if not st.session_state.training_data.empty:
        st.markdown("### 📋 Data Analysis")
        
        # Show data statistics in holographic cards
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="feature-card">
                <h4 style="color: #00d4ff; font-family: 'Inter', sans-serif; font-size: 1rem; margin-bottom: 0.5rem;">📊 Total Samples</h4>
                <div style="font-size: 2rem; font-weight: 700; color: #00d4ff; font-family: 'Inter', sans-serif;">{len(st.session_state.training_data)}</div>
                <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.5rem;">Exoplanet Candidates</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="feature-card">
                <h4 style="color: #f093fb; font-family: 'Inter', sans-serif; font-size: 1rem; margin-bottom: 0.5rem;">🔧 Features</h4>
                <div style="font-size: 2rem; font-weight: 700; color: #f093fb; font-family: 'Inter', sans-serif;">{len(st.session_state.training_data.columns)}</div>
                <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.5rem;">ML Features</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            # Detect target variable
            target_var = st.session_state.data_processor.detect_target_variable(st.session_state.training_data)
            if target_var:
                class_counts = st.session_state.training_data[target_var].value_counts()
                st.markdown(f"""
                <div class="feature-card">
                    <h4 style="color: #f5576c; font-family: 'Inter', sans-serif; font-size: 1rem; margin-bottom: 0.5rem;">🏷️ Classes ({target_var})</h4>
                    <div style="font-size: 2rem; font-weight: 700; color: #f5576c; font-family: 'Inter', sans-serif;">{len(class_counts)}</div>
                    <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.5rem;">Classification Types</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="feature-card">
                    <h4 style="color: #f5576c; font-family: 'Inter', sans-serif; font-size: 1rem; margin-bottom: 0.5rem;">🏷️ Target Variable</h4>
                    <div style="font-size: 1.2rem; font-weight: 700; color: #f5576c; font-family: 'Inter', sans-serif;">Not Found</div>
                    <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.5rem;">Auto-generate Labels</div>
                </div>
                """, unsafe_allow_html=True)
        
        with col4:
            missing_pct = (st.session_state.training_data.isnull().sum().sum() / 
                          (len(st.session_state.training_data) * len(st.session_state.training_data.columns)) * 100)
            color = '#38ef7d' if missing_pct < 10 else '#f5576c' if missing_pct > 30 else '#f093fb'
            st.markdown(f"""
            <div class="feature-card">
                <h4 style="color: {color}; font-family: 'Inter', sans-serif; font-size: 1rem; margin-bottom: 0.5rem;">📈 Data Quality</h4>
                <div style="font-size: 2rem; font-weight: 700; color: {color}; font-family: 'Inter', sans-serif;">{missing_pct:.1f}% Missing</div>
                <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.5rem;">Data Completeness</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Target variable analysis
        if target_var:
            st.markdown("### 🎯 Target Variable Analysis")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**Target Variable:** `{target_var}`")
                class_dist = st.session_state.training_data[target_var].value_counts()
                st.bar_chart(class_dist)
            
            with col2:
                st.markdown("**Class Distribution:**")
                for class_name, count in class_dist.items():
                    percentage = (count / len(st.session_state.training_data)) * 100
                    st.write(f"- **{class_name}**: {count} ({percentage:.1f}%)")
        else:
            st.markdown("### ⚠️ Target Variable Not Found")
            st.info("No target variable detected. The system will create synthetic labels based on data characteristics when training a model.")
        
        # Data preview
        st.markdown("### 📊 Data Preview")
        st.dataframe(st.session_state.training_data.head(10), width='stretch')


def show_data_management_page():
    """Display the data management page with modern UI."""
    st.markdown("# 📊 Data Management")
    
    # Tab layout for different data sources
    tab1, tab2, tab3 = st.tabs(["🌍 NASA Data", "📁 Upload CSV", "🌟 Light Curve Analysis"])
    
    with tab1:
        st.markdown("#### 🌍 Download NASA Datasets")
        
        col1, col2 = st.columns(2)
        
        with col1:
            mission = st.selectbox("Mission", ["kepler", "k2", "tess"], key="mission_select")
            limit = st.number_input("Record Limit", min_value=100, max_value=10000, value=1000, key="limit_input")
        
        with col2:
            if st.button("🚀 Download Data", width='stretch'):
                with st.spinner("Downloading NASA data..."):
                    try:
                        nasa_data = st.session_state.data_processor.download_nasa_data(mission, limit)
                        st.session_state.training_data = nasa_data
                        st.success(f"Downloaded {len(nasa_data)} records from {mission}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error downloading data: {e}")
    
    with tab2:
        st.markdown("#### 📁 Upload Custom CSV")
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Upload a CSV file with exoplanet data"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state.training_data = df
                st.success(f"Uploaded {len(df)} records")
                st.rerun()
            except Exception as e:
                st.error(f"Error reading file: {e}")
    
    with tab3:
        st.markdown("#### 🌟 Light Curve Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            target_name = st.text_input("Target Name", placeholder="e.g., Kepler-1", key="target_name")
            mission = st.selectbox("Mission", ["Kepler", "K2", "TESS"], key="lc_mission")
        
        with col2:
            if st.button("🔍 Analyze Light Curve", width='stretch'):
                if target_name:
                    with st.spinner("Analyzing light curve..."):
                        try:
                            features = st.session_state.data_processor.process_light_curve(target_name, mission)
                            if features:
                                st.success("Light curve analysis completed!")
                                st.json(features)
                            else:
                                st.warning("No light curve data found")
                        except Exception as e:
                            st.error(f"Error analyzing light curve: {e}")
    
    # Data preview and processing
    if not st.session_state.training_data.empty:
        st.markdown("### 🔍 Data Preview")
        
        # Show metrics in cards
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Rows", len(st.session_state.training_data))
        with col2:
            st.metric("Columns", len(st.session_state.training_data.columns))
        with col3:
            missing_pct = (st.session_state.training_data.isnull().sum().sum() / 
                          (len(st.session_state.training_data) * len(st.session_state.training_data.columns)) * 100)
            st.metric("Missing %", f"{missing_pct:.1f}%")
        with col4:
            if 'pl_disposition' in st.session_state.training_data.columns:
                class_counts = st.session_state.training_data['pl_disposition'].value_counts()
                st.metric("Classes", len(class_counts))
            else:
                st.metric("Classes", "Unknown")
        
        # Data preview
        st.dataframe(st.session_state.training_data.head(), width='stretch')
        
        # Processing options
        st.markdown("### ⚙️ Data Processing")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🧹 Clean Data", width='stretch'):
                with st.spinner("Cleaning data..."):
                    cleaned_data = st.session_state.data_processor.clean_data(st.session_state.training_data)
                    st.session_state.training_data = cleaned_data
                    st.success("Data cleaned successfully!")
                    st.rerun()
        
        with col2:
            if st.button("💾 Save Data", width='stretch'):
                filename = st.session_state.data_processor.save_training_data()
                st.success(f"Data saved to {filename}")


def show_model_training_page():
    """Display the model training page with modern UI."""
    st.markdown("# 🤖 Model Training")
    
    if st.session_state.training_data.empty:
        st.warning("Please load data first in the Data Management page.")
        return
    
    # Training configuration with modern cards
    st.markdown("### ⚙️ Training Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🎛️ Basic Settings")
        test_size = st.slider("Test Size", 0.1, 0.5, 0.2, 0.05)
        cv_folds = st.slider("CV Folds", 3, 10, 5)
        tune_hyperparams = st.checkbox("Tune Hyperparameters", value=False)
    
    with col2:
        st.markdown("#### 🔧 Advanced Settings")
        max_features = st.slider("Max Features", 5, 50, 20)
        handle_imbalance = st.checkbox("Handle Class Imbalance", value=True)
        random_state = st.number_input("Random State", value=42)
    
    # Start training with modern button
    if st.button("🚀 Train Model", width='stretch'):
        train_model(test_size, cv_folds, tune_hyperparams, max_features, handle_imbalance, random_state)


def show_predictions_page():
    """Display the predictions page with modern UI."""
    st.markdown("# 🔮 Predictions")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first in the Model Training page.")
        return
    
    # Prediction options with tabs
    tab1, tab2, tab3 = st.tabs(["📊 Bulk Predictions", "🎯 Single Prediction", "🌟 Light Curve Prediction"])
    
    with tab1:
        st.markdown("#### 📁 Upload CSV for Predictions")
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file for predictions",
            type="csv",
            key="prediction_file"
        )
        
        if uploaded_file is not None:
            try:
                pred_data = pd.read_csv(uploaded_file)
                
                # Process the data
                processed_data = st.session_state.data_processor.clean_data(pred_data)
                feature_data = st.session_state.data_processor.prepare_features(processed_data)
                
                # Ensure feature alignment with training data
                missing_features = set(st.session_state.classifier.feature_names) - set(feature_data.columns)
                if missing_features:
                    # Add missing features with default values
                    for feature in missing_features:
                        feature_data[feature] = 0.0
                
                # Reorder columns to match training data
                feature_data = feature_data[st.session_state.classifier.feature_names]
                
                X_scaled, _ = st.session_state.data_processor.transform(feature_data)
                
                # Make predictions
                predictions = st.session_state.classifier.predict(X_scaled)
                probabilities = st.session_state.classifier.predict_proba(X_scaled)
                
                # Create results DataFrame
                results_df = pred_data.copy()
                results_df['predicted_class'] = predictions
                results_df['confidence'] = np.max(probabilities, axis=1)
                
                st.session_state.predictions = results_df
                
                st.success(f"Predictions completed for {len(results_df)} samples")
                st.dataframe(results_df.head(), width='stretch')
                
                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"Error making predictions: {e}")
    
    with tab2:
        st.markdown("#### 🎯 Single Prediction")
        
        # Create input form
        with st.form("single_prediction"):
            st.markdown("Enter feature values for prediction:")
            
            # Get feature names from the trained model
            if st.session_state.classifier.feature_names:
                feature_inputs = {}
                for feature in st.session_state.classifier.feature_names[:10]:  # Limit to 10 features
                    feature_inputs[feature] = st.number_input(
                        feature, 
                        value=0.0,
                        key=f"single_{feature}"
                    )
                
                if st.form_submit_button("🔮 Predict"):
                    try:
                        # Create DataFrame with single row
                        single_row = pd.DataFrame([feature_inputs])
                        
                        # Ensure all required features are present
                        missing_features = set(st.session_state.classifier.feature_names) - set(single_row.columns)
                        if missing_features:
                            # Add missing features with default values
                            for feature in missing_features:
                                single_row[feature] = 0.0
                        
                        # Reorder columns to match training data
                        single_row = single_row[st.session_state.classifier.feature_names]
                        
                        # Make prediction
                        prediction = st.session_state.classifier.predict(single_row)
                        probability = st.session_state.classifier.predict_proba(single_row)
                        
                        # Display results with modern styling
                        col1, col2 = st.columns(2)
                        with col1:
                            st.success(f"Prediction: {prediction[0]}")
                        with col2:
                            st.info(f"Confidence: {np.max(probability):.3f}")
                    except Exception as e:
                        st.error(f"Prediction error: {e}")
                        st.info("Please ensure all feature values are provided correctly.")
    
    with tab3:
        st.markdown("#### 🌟 Light Curve Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            target_name = st.text_input("Target Name", key="lc_prediction")
        
        with col2:
            if st.button("🔍 Analyze and Predict", width='stretch'):
                if target_name:
                    with st.spinner("Analyzing light curve and making prediction..."):
                        try:
                            # Process light curve
                            lc_features = st.session_state.data_processor.process_light_curve(target_name)
                            
                            if lc_features:
                                # Convert to DataFrame
                                lc_df = pd.DataFrame([lc_features])
                                
                                # Ensure feature alignment with training data
                                missing_features = set(st.session_state.classifier.feature_names) - set(lc_df.columns)
                                if missing_features:
                                    # Add missing features with default values
                                    for feature in missing_features:
                                        lc_df[feature] = 0.0
                                
                                # Reorder columns to match training data
                                lc_df = lc_df[st.session_state.classifier.feature_names]
                                
                                # Make prediction
                                prediction = st.session_state.classifier.predict(lc_df)
                                probability = st.session_state.classifier.predict_proba(lc_df)
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.success(f"Prediction: {prediction[0]}")
                                with col2:
                                    st.info(f"Confidence: {np.max(probability):.3f}")
                                
                                # Show extracted features
                                st.markdown("#### Extracted Features")
                                st.json(lc_features)
                            else:
                                st.warning("No light curve data found")
                        except Exception as e:
                            st.error(f"Error: {e}")


def show_analytics_page():
    """Display the analytics page with modern visualizations."""
    st.markdown("# 📈 Analytics")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first to view analytics.")
        return
    
    # Model performance metrics
    st.markdown("### 📊 Model Performance")
    
    # Get feature importance
    feature_importance = st.session_state.classifier.get_feature_importance()
    
    # Create visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Feature importance plot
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
            height=500,
            yaxis={'categoryorder': 'total ascending'}
        )
        st.plotly_chart(fig_importance, width='stretch')
    
    with col2:
        # Model summary
        model_summary = st.session_state.classifier.get_model_summary()
        
        st.markdown("#### Model Summary")
        for key, value in model_summary.items():
            if key != 'feature_names':
                st.metric(key.replace('_', ' ').title(), str(value))
    
    # SHAP explanations
    st.markdown("### 🔍 Model Interpretability")
    
    if st.button("🧠 Generate SHAP Explanations", width='stretch'):
        with st.spinner("Generating SHAP explanations..."):
            try:
                # Use a sample of the training data for SHAP
                if not st.session_state.training_data.empty:
                    sample_data = st.session_state.training_data.sample(min(100, len(st.session_state.training_data)))
                    feature_data = st.session_state.data_processor.prepare_features(sample_data)
                    X_scaled, _ = st.session_state.data_processor.transform(feature_data)
                    
                    explanations = st.session_state.classifier.explain(X_scaled)
                    
                    if explanations:
                        st.success("SHAP explanations generated!")
                        
                        # Display feature importance from SHAP
                        st.dataframe(explanations['feature_importance'])
                    else:
                        st.warning("Could not generate SHAP explanations")
            except Exception as e:
                st.error(f"Error generating SHAP explanations: {e}")
    
    # Data distribution plots
    if not st.session_state.training_data.empty:
        st.markdown("### 📊 Data Distribution")
        
        # Select columns for visualization
        numeric_cols = st.session_state.training_data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            col1, col2 = st.columns(2)
            
            with col1:
                selected_col1 = st.selectbox("Select column for histogram", numeric_cols)
                fig_hist = px.histogram(
                    st.session_state.training_data,
                    x=selected_col1,
                    title=f"Distribution of {selected_col1}",
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                st.plotly_chart(fig_hist, width='stretch')
            
            with col2:
                if len(numeric_cols) >= 2:
                    selected_col2 = st.selectbox("Select second column for scatter plot", numeric_cols)
                    fig_scatter = px.scatter(
                        st.session_state.training_data,
                        x=selected_col1,
                        y=selected_col2,
                        title=f"{selected_col1} vs {selected_col2}",
                        color_discrete_sequence=px.colors.qualitative.Set3
                    )
                    st.plotly_chart(fig_scatter, width='stretch')


def show_settings_page():
    """Display the settings page with modern UI."""
    st.markdown("# ⚙️ Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💾 Model Management")
        
        if st.button("💾 Save Model", width='stretch'):
            if st.session_state.model_trained:
                filename = st.session_state.classifier.save_model()
                st.success(f"Model saved to {filename}")
            else:
                st.warning("No trained model to save")
        
        if st.button("📁 Load Model", width='stretch'):
            if st.session_state.classifier.load_model():
                st.session_state.model_trained = True
                st.success("Model loaded successfully!")
                st.rerun()
            else:
                st.error("Failed to load model")
        
        if st.button("🗑️ Clear Model", width='stretch'):
            st.session_state.classifier = ExoplanetClassifier()
            st.session_state.model_trained = False
            st.success("Model cleared!")
            st.rerun()
    
    with col2:
        st.markdown("### 🗃️ Data Management")
        
        if st.button("💾 Save Data", width='stretch'):
            if not st.session_state.training_data.empty:
                filename = st.session_state.data_processor.save_training_data()
                st.success(f"Data saved to {filename}")
            else:
                st.warning("No data to save")
        
        if st.button("📁 Load Data", width='stretch'):
            loaded_data = st.session_state.data_processor.load_training_data()
            if not loaded_data.empty:
                st.session_state.training_data = loaded_data
                st.success("Data loaded successfully!")
                st.rerun()
            else:
                st.warning("No saved data found")
        
        if st.button("🗑️ Clear Data", width='stretch'):
            st.session_state.training_data = pd.DataFrame()
            st.success("Data cleared!")
            st.rerun()
    
    # Application settings
    st.markdown("### 🔧 Application Settings")
    
    # Configuration display
    with open("config.yaml", 'r') as file:
        config = yaml.safe_load(file)
    
    st.json(config)


def train_default_model():
    """Train a model with default settings."""
    if st.session_state.training_data.empty:
        st.error("No training data available!")
        return
    
    with st.spinner("Training model with default settings..."):
        try:
            # Prepare data
            cleaned_data = st.session_state.data_processor.clean_data(st.session_state.training_data)
            feature_data = st.session_state.data_processor.prepare_features(cleaned_data)
            
            # Detect or create target variable
            target_var = st.session_state.data_processor.detect_target_variable(cleaned_data)
            
            if target_var is None:
                st.info("No target variable found. Creating synthetic labels based on data characteristics...")
                cleaned_data = st.session_state.data_processor.create_synthetic_target(cleaned_data)
                y = cleaned_data['pl_disposition']
            else:
                y = cleaned_data[target_var]
                # If target variable has different name, rename it for consistency
                if target_var != 'pl_disposition':
                    cleaned_data['pl_disposition'] = y
                    st.info(f"Using target variable: {target_var}")
            
            # Transform data
            X_scaled, y_encoded = st.session_state.data_processor.fit_transform(feature_data, y)
            
            # Handle class imbalance
            X_balanced, y_balanced = st.session_state.data_processor.handle_imbalance(X_scaled, y_encoded)
            
            # Split data
            X_train, X_test, y_train, y_test = st.session_state.data_processor.split_data(X_balanced, y_balanced)
            
            # Train model
            metrics = st.session_state.classifier.train(X_train, y_train, X_test, y_test)
            
            # Store results
            st.session_state.model_trained = True
            st.session_state.feature_importance = st.session_state.classifier.get_feature_importance()
            
            st.success("Model trained successfully!")
            
            # Display metrics in modern cards
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
            with col2:
                st.metric("Precision", f"{metrics['precision']:.3f}")
            with col3:
                st.metric("Recall", f"{metrics['recall']:.3f}")
            with col4:
                st.metric("F1-Score", f"{metrics['f1_score']:.3f}")
            
        except Exception as e:
            st.error(f"Error training model: {e}")


def train_model(test_size, cv_folds, tune_hyperparams, max_features, handle_imbalance, random_state):
    """Train the model with custom settings."""
    if st.session_state.training_data.empty:
        st.error("No training data available!")
        return
    
    with st.spinner("Training model with custom settings..."):
        try:
            # Prepare data
            cleaned_data = st.session_state.data_processor.clean_data(st.session_state.training_data)
            feature_data = st.session_state.data_processor.prepare_features(cleaned_data)
            
            # Limit features if needed
            if len(feature_data.columns) > max_features:
                # Select top features by variance
                feature_vars = feature_data.var().sort_values(ascending=False)
                top_features = feature_vars.head(max_features).index
                feature_data = feature_data[top_features]
            
            # Detect or create target variable
            target_var = st.session_state.data_processor.detect_target_variable(cleaned_data)
            
            if target_var is None:
                st.info("No target variable found. Creating synthetic labels based on data characteristics...")
                cleaned_data = st.session_state.data_processor.create_synthetic_target(cleaned_data)
                y = cleaned_data['pl_disposition']
            else:
                y = cleaned_data[target_var]
                # If target variable has different name, rename it for consistency
                if target_var != 'pl_disposition':
                    cleaned_data['pl_disposition'] = y
                    st.info(f"Using target variable: {target_var}")
            
            # Transform data
            X_scaled, y_encoded = st.session_state.data_processor.fit_transform(feature_data, y)
            
            # Handle class imbalance
            if handle_imbalance:
                X_balanced, y_balanced = st.session_state.data_processor.handle_imbalance(X_scaled, y_encoded)
            else:
                X_balanced, y_balanced = X_scaled, y_encoded
            
            # Split data
            X_train, X_test, y_train, y_test = st.session_state.data_processor.split_data(
                X_balanced, y_balanced, test_size
            )
            
            # Train model
            metrics = st.session_state.classifier.train(
                X_train, y_train, X_test, y_test, tune_hyperparams
            )
            
            # Store results
            st.session_state.model_trained = True
            st.session_state.feature_importance = st.session_state.classifier.get_feature_importance()
            
            st.success("Model trained successfully!")
            
            # Display metrics in modern cards
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
            with col2:
                st.metric("Precision", f"{metrics['precision']:.3f}")
            with col3:
                st.metric("Recall", f"{metrics['recall']:.3f}")
            with col4:
                st.metric("F1-Score", f"{metrics['f1_score']:.3f}")
            
        except Exception as e:
            st.error(f"Error training model: {e}")


def main():
    """Main application function."""
    # Initialize session state
    initialize_session_state()
    
    # Clean sidebar navigation
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 1.5rem; background: linear-gradient(135deg, rgba(0, 212, 255, 0.08) 0%, rgba(102, 126, 234, 0.08) 100%); border-radius: 12px; margin-bottom: 2rem; border: 1px solid rgba(0, 212, 255, 0.1);">
        <h2 style="color: #00d4ff; margin: 0; font-family: 'Inter', sans-serif; font-size: 1.5rem; font-weight: 700;">🌌 Exoplanet AI</h2>
        <p style="color: #e2e8f0; margin: 0.5rem 0 0 0; font-family: 'Inter', sans-serif; font-size: 0.9rem;">Discover New Worlds</p>
        <div style="margin-top: 1rem; display: flex; justify-content: center; gap: 0.5rem;">
            <span style="color: #00d4ff; font-size: 1.2rem;">🚀</span>
            <span style="color: #f093fb; font-size: 1.2rem;">🌟</span>
            <span style="color: #667eea; font-size: 1.2rem;">✨</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Navigation menu
    pages = {
        "🏠 Home": "home",
        "📊 Data Management": "data",
        "🤖 Model Training": "training",
        "🔮 Predictions": "predictions",
        "📈 Analytics": "analytics",
        "⚙️ Settings": "settings"
    }
    
    selected_page = st.sidebar.selectbox("Navigate", list(pages.keys()))
    
    # Route to appropriate page
    if pages[selected_page] == "home":
        show_home_page()
    elif pages[selected_page] == "data":
        show_data_management_page()
    elif pages[selected_page] == "training":
        show_model_training_page()
    elif pages[selected_page] == "predictions":
        show_predictions_page()
    elif pages[selected_page] == "analytics":
        show_analytics_page()
    elif pages[selected_page] == "settings":
        show_settings_page()
    
    # Clean Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="text-align: center; color: #e2e8f0; font-family: 'Inter', sans-serif; padding: 1rem 0;">
        <p style="margin: 0; font-size: 0.9rem; color: #00d4ff; font-weight: 600;">🌌 Exoplanet Detection AI</p>
        <p style="margin: 0.5rem 0; font-size: 0.8rem; color: #94a3b8;">Powered by XGBoost & Streamlit</p>
        <div style="margin-top: 0.5rem; font-size: 0.7rem; color: #64748b;">
            <div>🚀 NASA Datasets</div>
            <div>🤖 Machine Learning</div>
            <div>🌟 Discover Worlds</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()