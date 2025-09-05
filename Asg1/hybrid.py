import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set page config
st.set_page_config(
    page_title="Car Price Prediction System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .prediction-result {
        font-size: 2rem;
        font-weight: bold;
        color: #27ae60;
        text-align: center;
        padding: 1rem;
        background-color: #e8f5e8;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions
def to_float(s):
    """Extract first numeric token from a string like '23.4 kmpl' -> 23.4"""
    if pd.isna(s):
        return np.nan
    m = re.search(r'([0-9]+(?:\.[0-9]+)?)', str(s))
    return float(m.group(1)) if m else np.nan

def make_onehot_encoder():
    """Return a OneHotEncoder that works across sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

@st.cache_data
def load_data():
    """Load and preprocess the car data"""
    try:
        df = pd.read_csv('Cardetails.csv')
        
        # Extract numeric values from text columns
        for col in ["mileage", "engine", "max_power", "torque"]:
            if col in df.columns:
                df[col + "_num"] = df[col].map(to_float)
        
        # Calculate car age
        CURRENT_YEAR = 2025
        if "year" in df.columns:
            df["age"] = CURRENT_YEAR - df["year"]
            df.loc[df["age"] < 0, "age"] = np.nan
        
        # Extract brand from car name
        if "name" in df.columns:
            df["brand"] = df["name"].astype(str).str.split().str[0]
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def prepare_features(df):
    """Prepare features for model training"""
    num_candidates = ["km_driven", "mileage_num", "engine_num", "max_power_num", "seats", "age", "torque_num"]
    cat_candidates = ["fuel", "seller_type", "transmission", "owner", "brand"]
    
    features_num = [c for c in num_candidates if c in df.columns]
    features_cat = [c for c in cat_candidates if c in df.columns]
    
    X_all = df[features_num + features_cat].copy()
    y_cont_all = df["selling_price"].copy()
    
    return X_all, y_cont_all, features_num, features_cat

def create_preprocessor(features_num, features_cat):
    """Create preprocessing pipeline"""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_onehot_encoder()),
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, features_num),
            ("cat", categorical_transformer, features_cat),
        ],
        remainder="drop",
    )
    
    return preprocessor

def compute_bins(y_series):
    """Compute 4-bin thresholds using quartiles"""
    q1, q2, q3 = y_series.quantile([0.25, 0.5, 0.75]).values.tolist()
    bins = [-np.inf, q1, q2, q3, np.inf]
    labels = ["Budget", "Mid", "Upper", "Premium"]
    return bins, labels

def create_hybrid_models():
    """Create the three hybrid models"""
    # Hybrid 1: LogisticRegression + SVM(RBF)
    hybrid1 = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)),
            ("svm", SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, random_state=42)),
        ],
        voting="soft",
    )
    
    # Hybrid 2: RandomForest + KNN
    hybrid2 = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=400, random_state=42)),
            ("knn", KNeighborsClassifier(n_neighbors=15)),
        ],
        voting="soft",
    )
    
    # Hybrid 3: MLP + HistGradientBoosting
    hybrid3 = VotingClassifier(
        estimators=[
            ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", 
                                solver="adam", max_iter=300, random_state=42, early_stopping=True)),
            ("hgb", HistGradientBoostingClassifier(learning_rate=0.1, max_iter=200, random_state=42)),
        ],
        voting="soft",
    )
    
    return {
        "Hybrid 1 (LR + SVM)": hybrid1,
        "Hybrid 2 (RF + KNN)": hybrid2, 
        "Hybrid 3 (MLP + HGB)": hybrid3
    }

# Main App
def main():
    st.markdown('<h1 class="main-header">🚗 Car Price Prediction System</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #7f8c8d;">Advanced ML-based Car Price Range Classification using Hybrid Models</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🔧 Model Configuration")
    
    # Load data
    df = load_data()
    if df is None:
        st.error("Failed to load data. Please ensure 'Cardetails.csv' is in the correct location.")
        return
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "📊 Data Explorer", "🤖 Model Training", "🔮 Prediction"])
    
    with tab1:
        # Home page with overview
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Total Cars", len(df))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Features", len([c for c in df.columns if c not in ['name', 'selling_price']]))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Price Range", f"₹{df['selling_price'].min():,.0f} - ₹{df['selling_price'].max():,.0f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Model Overview
        st.markdown('<h2 class="sub-header">🤖 Hybrid Models Overview</h2>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **Hybrid Model 1**
            - Logistic Regression
            - Support Vector Machine (RBF)
            - Voting: Soft
            """)
        
        with col2:
            st.markdown("""
            **Hybrid Model 2**
            - Random Forest
            - K-Nearest Neighbors
            - Voting: Soft
            """)
        
        with col3:
            st.markdown("""
            **Hybrid Model 3**
            - Multi-layer Perceptron
            - Hist Gradient Boosting
            - Voting: Soft
            """)
    
    with tab2:
        # Data exploration
        st.markdown('<h2 class="sub-header">📊 Data Exploration</h2>', unsafe_allow_html=True)
        
        # Basic statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Dataset Overview")
            st.write(f"**Shape:** {df.shape}")
            st.write(f"**Missing Values:**")
            missing_data = df.isnull().sum().sort_values(ascending=False).head(10)
            st.write(missing_data)
        
        with col2:
            st.subheader("Price Distribution")
            fig = px.histogram(df, x='selling_price', nbins=50, title='Selling Price Distribution')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature distributions
        st.subheader("Feature Analysis")
        
        feature_choice = st.selectbox(
            "Select feature to analyze:",
            ['fuel', 'transmission', 'seller_type', 'owner', 'year']
        )
        
        if feature_choice in df.columns:
            fig = px.box(df, x=feature_choice, y='selling_price', title=f'Price by {feature_choice}')
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap
        st.subheader("Feature Correlation")
        
        # Prepare numeric data for correlation
        for col in ["mileage", "engine", "max_power", "torque"]:
            if col in df.columns:
                df[col + "_num"] = df[col].map(to_float)
        
        df["age"] = 2025 - df["year"]
        
        numeric_cols = ["km_driven", "mileage_num", "engine_num", "max_power_num", 
                       "seats", "age", "torque_num", "selling_price"]
        
        corr_df = df[numeric_cols].dropna()
        corr_matrix = corr_df.corr()
        
        fig = px.imshow(corr_matrix, 
                       title="Feature Correlation Heatmap",
                       color_continuous_scale="RdBu_r",
                       aspect="auto")
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Model training
        st.markdown('<h2 class="sub-header">🤖 Model Training & Evaluation</h2>', unsafe_allow_html=True)
        
        if st.button("🚀 Train Models", type="primary"):
            with st.spinner("Training hybrid models..."):
                # Prepare data
                X_all, y_cont_all, features_num, features_cat = prepare_features(df)
                
                # Train-test split
                X_train, X_test, y_cont_train, y_cont_test = train_test_split(
                    X_all, y_cont_all, test_size=0.2, random_state=42
                )
                
                # Compute bins and create target labels
                bin_edges, class_labels = compute_bins(y_cont_train)
                y_train = pd.cut(y_cont_train, bins=bin_edges, labels=class_labels)
                y_test = pd.cut(y_cont_test, bins=bin_edges, labels=class_labels)
                
                # Create preprocessor
                preprocessor = create_preprocessor(features_num, features_cat)
                
                # Create hybrid models
                models = create_hybrid_models()
                
                # Train and evaluate models
                results = []
                trained_models = {}
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, (name, model) in enumerate(models.items()):
                    status_text.text(f"Training {name}...")
                    
                    # Create pipeline
                    pipe = Pipeline(steps=[
                        ('preprocess', preprocessor),
                        ('model', model)
                    ])
                    
                    # Train model
                    pipe.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = pipe.predict(X_test)
                    
                    # Calculate metrics
                    accuracy = accuracy_score(y_test, y_pred)
                    
                    results.append({
                        'Model': name,
                        'Test Accuracy': accuracy,
                        'Training Samples': len(X_train),
                        'Test Samples': len(X_test)
                    })
                    
                    trained_models[name] = pipe
                    
                    progress_bar.progress((i + 1) / len(models))
                
                status_text.text("Training completed!")
                
                # Display results
                st.success("🎉 Model training completed!")
                
                results_df = pd.DataFrame(results)
                results_df = results_df.sort_values('Test Accuracy', ascending=False).reset_index(drop=True)
                
                # Display metrics table
                st.subheader("📈 Model Performance Comparison")
                st.dataframe(results_df, use_container_width=True)
                
                # Visualization
                fig = px.bar(results_df, x='Model', y='Test Accuracy', 
                           title='Model Accuracy Comparison',
                           color='Test Accuracy',
                           color_continuous_scale='viridis')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Store in session state
                st.session_state.trained_models = trained_models
                st.session_state.preprocessor = preprocessor
                st.session_state.bin_edges = bin_edges
                st.session_state.class_labels = class_labels
                st.session_state.features_num = features_num
                st.session_state.features_cat = features_cat
                st.session_state.results_df = results_df
    
    with tab4:
        # Prediction interface
        st.markdown('<h2 class="sub-header">🔮 Car Price Prediction</h2>', unsafe_allow_html=True)
        
        if 'trained_models' not in st.session_state:
            st.warning("⚠️ Please train the models first in the 'Model Training' tab.")
            return
        
        # Input form
        st.subheader("📝 Enter Car Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Numeric inputs
            km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=500000, value=50000)
            mileage = st.number_input("Mileage (kmpl)", min_value=5.0, max_value=35.0, value=18.0)
            engine = st.number_input("Engine Size (CC)", min_value=500, max_value=5000, value=1200)
            max_power = st.number_input("Max Power (bhp)", min_value=30.0, max_value=500.0, value=80.0)
            seats = st.selectbox("Number of Seats", [4, 5, 6, 7, 8, 9, 10], index=1)
            age = st.number_input("Car Age (years)", min_value=0, max_value=30, value=5)
            torque = st.number_input("Torque (Nm)", min_value=50.0, max_value=1000.0, value=150.0)
        
        with col2:
            # Categorical inputs
            fuel_options = ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric']
            fuel = st.selectbox("Fuel Type", fuel_options)
            
            seller_type_options = ['Individual', 'Dealer', 'Trustmark Dealer']
            seller_type = st.selectbox("Seller Type", seller_type_options)
            
            transmission_options = ['Manual', 'Automatic']
            transmission = st.selectbox("Transmission", transmission_options)
            
            owner_options = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner']
            owner = st.selectbox("Owner Type", owner_options)
            
            brand_options = ['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Tata', 'Mahindra', 'Ford', 'Chevrolet', 'Renault', 'Skoda']
            brand = st.selectbox("Brand", brand_options)
        
        if st.button("🎯 Predict Price Range", type="primary"):
            # Prepare input data
            input_data = pd.DataFrame({
                'km_driven': [km_driven],
                'mileage_num': [mileage],
                'engine_num': [engine],
                'max_power_num': [max_power],
                'seats': [seats],
                'age': [age],
                'torque_num': [torque],
                'fuel': [fuel],
                'seller_type': [seller_type],
                'transmission': [transmission],
                'owner': [owner],
                'brand': [brand]
            })
            
            # Make predictions with all models
            st.subheader("🎯 Prediction Results")
            
            predictions = {}
            for name, model in st.session_state.trained_models.items():
                pred = model.predict(input_data)[0]
                pred_proba = model.predict_proba(input_data)[0]
                predictions[name] = {
                    'prediction': pred,
                    'confidence': max(pred_proba)
                }
            
            # Display predictions
            cols = st.columns(len(predictions))
            
            for i, (model_name, result) in enumerate(predictions.items()):
                with cols[i]:
                    st.markdown(f"""
                    <div class="prediction-result">
                        <h4>{model_name}</h4>
                        <p>{result['prediction']}</p>
                        <small>Confidence: {result['confidence']:.2%}</small>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Ensemble prediction (majority voting)
            st.markdown("---")
            st.subheader("🏆 Ensemble Prediction")
            
            pred_values = [pred['prediction'] for pred in predictions.values()]
            ensemble_pred = max(set(pred_values), key=pred_values.count)
            ensemble_confidence = pred_values.count(ensemble_pred) / len(pred_values)
            
            st.markdown(f"""
            <div class="prediction-result" style="background-color: #fff3cd; border-left: 5px solid #ffc107;">
                <h3>Final Prediction: {ensemble_pred}</h3>
                <p>Consensus Confidence: {ensemble_confidence:.2%}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Price range information
            st.subheader("💰 Price Range Guide")
            
            price_ranges = {
                'Budget': '₹30,000 - ₹2,54,000',
                'Mid': '₹2,54,000 - ₹4,50,000', 
                'Upper': '₹4,50,000 - ₹6,80,000',
                'Premium': '₹6,80,000+'
            }
            
            range_cols = st.columns(4)
            for i, (category, price_range) in enumerate(price_ranges.items()):
                with range_cols[i]:
                    is_predicted = (ensemble_pred == category)
                    style = "background-color: #d4edda; border: 2px solid #28a745;" if is_predicted else "background-color: #f8f9fa;"
                    
                    st.markdown(f"""
                    <div style="{style} padding: 1rem; border-radius: 10px; text-align: center; margin: 0.5rem 0;">
                        <h5>{category}</h5>
                        <p>{price_range}</p>
                    </div>
                    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()