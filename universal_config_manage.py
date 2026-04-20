# universal_config_manager.py
import json
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import streamlit as st

class UniversalConfigManager:
    """Manages configurations for multiple universities"""
    
    def __init__(self, config_dir="university_configs"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        
    def detect_data_structure(self, df):
        """Auto-detect the structure of any CSV file"""
        detection = {
            'university_name': None,
            'columns': {},
            'assessment_patterns': [],
            'categorical_fields': [],
            'numeric_fields': [],
            'possible_targets': []
        }
        
        # Analyze each column
        for col in df.columns:
            col_lower = col.lower()
            
            # Detect assessment types
            if any(word in col_lower for word in ['cat', 'quiz', 'test', 'exam', 'assignment', 'midterm', 'final']):
                detection['assessment_patterns'].append({
                    'column': col,
                    'type': self._classify_assessment(col_lower),
                    'data_type': 'numeric'
                })
            
            # Detect categorical fields
            if df[col].dtype == 'object' or df[col].nunique() < 10:
                detection['categorical_fields'].append(col)
            
            # Detect numeric fields
            if pd.api.types.is_numeric_dtype(df[col]):
                detection['numeric_fields'].append(col)
            
            # Detect possible target (final grade/exam)
            if 'final' in col_lower or 'exam' in col_lower or 'grade' in col_lower:
                detection['possible_targets'].append(col)
        
        return detection
    
    def _classify_assessment(self, col_name):
        """Classify assessment type from column name"""
        if 'cat' in col_name:
            return 'continuous_assessment'
        elif 'quiz' in col_name:
            return 'quiz'
        elif 'assignment' in col_name:
            return 'assignment'
        elif 'midterm' in col_name:
            return 'midterm'
        elif 'final' in col_name or 'exam' in col_name:
            return 'final_exam'
        else:
            return 'other_assessment'
    
    def create_config_template(self, university_name, detection):
        """Generate a configuration template based on detected structure"""
        
        config = {
            'university': {
                'name': university_name,
                'id': university_name.lower().replace(' ', '_'),
                'created_date': datetime.now().isoformat(),
                'version': '1.0'
            },
            'data_schema': {
                'file_format': 'csv',
                'encoding': 'utf-8',
                'date_columns': []
            },
            'features': {
                'academic': {},
                'behavioral': {},
                'demographic': {},
                'historical': {}
            },
            'target': {
                'column': None,
                'type': 'regression',
                'threshold': 40
            },
            'mappings': {}
        }
        
        # Add detected assessments
        for assessment in detection['assessment_patterns']:
            category = assessment['type']
            if category != 'final_exam':  # Don't add target here
                config['features']['academic'][assessment['column']] = {
                    'source_column': assessment['column'],
                    'weight': 1.0,
                    'normalize': True,
                    'max_score': 100
                }
        
        # Add categorical fields
        for cat_field in detection['categorical_fields']:
            if cat_field not in [a['column'] for a in detection['assessment_patterns']]:
                config['features']['demographic'][cat_field] = {
                    'source_column': cat_field,
                    'encoding': 'label',
                    'weight': 0.5
                }
        
        # Suggest target
        if detection['possible_targets']:
            config['target']['column'] = detection['possible_targets'][0]
            config['target']['suggested'] = detection['possible_targets']
        
        return config
    
    def save_config(self, config, filename):
        """Save configuration to file"""
        filepath = self.config_dir / filename
        with open(filepath, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        return filepath
    
    def load_config(self, university_id):
        """Load configuration for a university"""
        filepath = self.config_dir / f"{university_id}.yaml"
        if filepath.exists():
            with open(filepath, 'r') as f:
                return yaml.safe_load(f)
        return None
    
    def list_universities(self):
        """List all configured universities"""
        configs = list(self.config_dir.glob("*.yaml"))
        return [c.stem for c in configs]

# Streamlit UI for configuration
def config_ui():
    st.title("🏛️ Universal University Configuration")
    st.markdown("Configure your university's data structure for the prediction system")
    
    manager = UniversalConfigManager()
    
    tab1, tab2, tab3 = st.tabs(["📝 New Configuration", "📋 Existing Configs", "🔄 Auto-Detect"])
    
    with tab1:
        st.subheader("Create New University Configuration")
        
        university_name = st.text_input("University Name")
        
        col1, col2 = st.columns(2)
        with col1:
            target_column = st.text_input("Target Column (Final Grade/Exam)")
            pass_threshold = st.number_input("Passing Threshold", min_value=0, max_value=100, value=40)
        
        with col2:
            target_type = st.selectbox("Target Type", ["regression", "classification"])
            if target_type == "classification":
                classes = st.text_input("Class labels (comma-separated)", "A,B,C,D,F")
        
        st.subheader("Feature Mapping")
        
        # Dynamic feature addition
        if 'features' not in st.session_state:
            st.session_state.features = []
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            feature_name = st.text_input("Feature Name", key="feature_name")
        with col2:
            source_column = st.text_input("Source Column", key="source_col")
        with col3:
            category = st.selectbox("Category", ["academic", "behavioral", "demographic", "historical"], key="category")
        with col4:
            weight = st.number_input("Weight", min_value=0.0, max_value=1.0, value=0.1, step=0.05, key="weight")
        
        if st.button("➕ Add Feature"):
            st.session_state.features.append({
                'name': feature_name,
                'source': source_column,
                'category': category,
                'weight': weight
            })
            st.success(f"Added feature: {feature_name}")
        
        # Display current features
        if st.session_state.features:
            st.write("Current Features:")
            for f in st.session_state.features:
                st.write(f"- {f['name']} ← {f['source']} ({f['category']}, weight: {f['weight']})")
        
        if st.button("💾 Save Configuration"):
            config = {
                'university': {
                    'name': university_name,
                    'id': university_name.lower().replace(' ', '_'),
                    'created': datetime.now().isoformat()
                },
                'target': {
                    'column': target_column,
                    'type': target_type,
                    'threshold': pass_threshold
                },
                'features': {}
            }
            
            # Group features by category
            for f in st.session_state.features:
                if f['category'] not in config['features']:
                    config['features'][f['category']] = {}
                config['features'][f['category']][f['name']] = {
                    'source_column': f['source'],
                    'weight': f['weight']
                }
            
            manager.save_config(config, f"{config['university']['id']}.yaml")
            st.success(f"✅ Configuration saved for {university_name}")
    
    with tab2:
        st.subheader("Existing Configurations")
        universities = manager.list_universities()
        
        if universities:
            selected = st.selectbox("Select University", universities)
            config = manager.load_config(selected)
            
            if config:
                st.json(config)
                
                if st.button("🗑️ Delete Configuration"):
                    Path(manager.config_dir / f"{selected}.yaml").unlink()
                    st.warning(f"Deleted {selected}")
                    st.rerun()
        else:
            st.info("No configurations found. Create one in the 'New Configuration' tab.")
    
    with tab3:
        st.subheader("Auto-Detect from CSV")
        
        uploaded_file = st.file_uploader("Upload your university's data CSV", type=['csv'])
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write("Data Preview:")
            st.dataframe(df.head())
            
            detection = manager.detect_data_structure(df)
            
            st.subheader("Detected Structure:")
            st.write(f"**Columns:** {len(df.columns)}")
            st.write(f"**Numeric fields:** {len(detection['numeric_fields'])}")
            st.write(f"**Categorical fields:** {len(detection['categorical_fields'])}")
            st.write(f"**Assessments found:** {len(detection['assessment_patterns'])}")
            
            if detection['possible_targets']:
                st.info(f"💡 Possible target columns: {detection['possible_targets']}")
            
            if st.button("🔧 Generate Configuration from Detection"):
                config = manager.create_config_template("New_University", detection)
                filename = f"auto_detected_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
                manager.save_config(config, filename)
                st.success(f"✅ Configuration generated: {filename}")
                st.json(config)

# ============================================
# FILE 7: universal_predictor.py
# ============================================
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
from pathlib import Path

class UniversalPredictor:
    """Works with ANY university configuration"""
    
    def __init__(self, config_path):
        self.config = self._load_config(config_path)
        self.university_id = self.config['university']['id']
        self.models = {}
        self.scalers = {}
        
    def _load_config(self, config_path):
        """Load configuration file"""
        import yaml
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def transform_data(self, df, is_training=False):
        """Transform ANY university's data to features"""
        features = {}
        
        # Process each feature based on config
        for category in self.config.get('features', {}):
            for feature_name, feature_config in self.config['features'][category].items():
                source_col = feature_config['source_column']
                
                if source_col in df.columns:
                    # Extract feature
                    data = df[source_col].values
                    
                    # Handle missing values
                    if pd.isna(data).any():
                        data = pd.Series(data).fillna(data.mean() if pd.api.types.is_numeric_dtype(data) else 'unknown').values
                    
                    # Normalize if needed
                    if feature_config.get('normalize', False):
                        if 'max_score' in feature_config:
                            data = data / feature_config['max_score'] * 100
                    
                    features[feature_name] = data
                else:
                    # Use default if column missing
                    features[feature_name] = np.zeros(len(df))
        
        # Create feature matrix
        X = pd.DataFrame(features)
        
        # Handle categorical variables
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        
        return X
    
    def train(self, df, target_col=None):
        """Train model for a university"""
        # Get target
        target_col = target_col or self.config['target']['column']
        y = df[target_col].values
        
        # Transform features
        X = self.transform_data(df, is_training=True)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model based on target type
        if self.config['target']['type'] == 'regression':
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        model.fit(X_scaled, y)
        
        # Save model
        model_path = Path(f"universal_models/{self.university_id}")
        model_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path / "model.pkl")
        joblib.dump(scaler, model_path / "scaler.pkl")
        joblib.dump(X.columns.tolist(), model_path / "features.pkl")
        
        return model
    
    def predict(self, df):
        """Predict for new data"""
        # Load model
        model_path = Path(f"universal_models/{self.university_id}")
        model = joblib.load(model_path / "model.pkl")
        scaler = joblib.load(model_path / "scaler.pkl")
        feature_cols = joblib.load(model_path / "features.pkl")
        
        # Transform features
        X = self.transform_data(df)
        
        # Ensure same columns as training
        for col in feature_cols:
            if col not in X.columns:
                X[col] = 0
        X = X[feature_cols]
        
        # Scale and predict
        X_scaled = scaler.transform(X)
        predictions = model.predict(X_scaled)
        
        # Add predictions to dataframe
        result_df = df.copy()
        result_df['predicted_score'] = predictions
        
        # Add risk categories
        threshold = self.config['target'].get('threshold', 40)
        result_df['risk'] = pd.cut(
            predictions,
            bins=[0, threshold, threshold+20, 100],
            labels=['High Risk', 'Medium Risk', 'Low Risk']
        )
        
        return result_df

# ============================================
# FILE 8: universal_dashboard.py
# ============================================
import streamlit as st
from pathlib import Path

def universal_dashboard():
    st.title("🌍 Universal Student Performance Prediction")
    st.markdown("Works with any university - just upload your configuration!")
    
    manager = UniversalConfigManager()
    
    # Select university
    universities = manager.list_universities()
    
    if not universities:
        st.warning("No universities configured. Please go to the Configuration page first.")
        return
    
    selected_university = st.selectbox("Select University", universities)
    config = manager.load_config(selected_university)
    
    if config:
        st.subheader(f"📊 {config['university']['name']}")
        
        # Upload data
        uploaded_file = st.file_uploader("Upload student data CSV", type=['csv'])
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            
            # Initialize predictor
            predictor = UniversalPredictor(Path(manager.config_dir) / f"{selected_university}.yaml")
            
            # Check if model exists, train if not
            model_path = Path(f"universal_models/{selected_university}/model.pkl")
            if not model_path.exists():
                if st.button("🏋️ Train Model"):
                    with st.spinner("Training model..."):
                        predictor.train(df)
                    st.success("Model trained successfully!")
            
            # Make predictions
            if st.button("🔮 Predict Final Scores"):
                with st.spinner("Making predictions..."):
                    results = predictor.predict(df)
                
                st.success(f"✅ Predictions complete for {len(results)} students")
                
                # Display results
                st.subheader("Prediction Results")
                display_cols = ['predicted_score', 'risk']
                if 'student_name' in results.columns:
                    display_cols = ['student_name'] + display_cols
                if 'student_id' in results.columns:
                    display_cols = ['student_id'] + display_cols
                
                st.dataframe(results[display_cols])
                
                # Download
                csv = results.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions",
                    data=csv,
                    file_name=f"{selected_university}_predictions.csv",
                    mime="text/csv"
                )
                
                # Show risk distribution
                st.subheader("Risk Distribution")
                risk_counts = results['risk'].value_counts()
                st.bar_chart(risk_counts)

# ============================================
# FILE 9: app.py (Main entry point)
# ============================================
import streamlit as st

def main():
    st.set_page_config(
        page_title="Universal Student Prediction System",
        page_icon="🌍",
        layout="wide"
    )
    
    st.sidebar.title("🌍 Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["🏠 Home", "⚙️ Configure University", "🔮 Predict", "📊 Dashboard", "📈 Analytics"]
    )
    
    if page == "🏠 Home":
        st.title("Universal Student Performance Prediction System")
        st.markdown("""
        ### Welcome to the Future of Student Success
        
        This system can work with **ANY university** regardless of:
        - Different assessment structures
        - Different grading systems  
        - Different data formats
        - Different course structures
        
        ### How it works:
        1. **Configure** your university's data structure
        2. **Upload** your student data
        3. **Get** instant predictions and risk assessments
        
        ### Supported Features:
        - ✅ Multiple assessment types (CATs, Quizzes, Assignments, Exams)
        - ✅ Customizable feature weights
        - ✅ Automatic risk classification
        - ✅ Real-time predictions
        - ✅ Exportable reports
        """)
        
    elif page == "⚙️ Configure University":
        from universal_config_manager import config_ui
        config_ui()
        
    elif page == "🔮 Predict":
        from universal_dashboard import universal_dashboard
        universal_dashboard()
        
    elif page == "📊 Dashboard":
        st.title("University Analytics Dashboard")
        st.info("Upload predictions to see analytics")
        
        uploaded_predictions = st.file_uploader("Upload prediction results CSV", type=['csv'])
        if uploaded_predictions:
            df = pd.read_csv(uploaded_predictions)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Students", len(df))
            with col2:
                st.metric("High Risk", len(df[df['risk'] == 'High Risk']))
            with col3:
                st.metric("Average Score", f"{df['predicted_score'].mean():.1f}")
            
            st.bar_chart(df['risk'].value_counts())
            
    elif page == "📈 Analytics":
        st.title("Cross-University Analytics")
        st.info("Compare performance across multiple universities")
        
        manager = UniversalConfigManager()
        universities = manager.list_universities()
        
        if universities:
            selected = st.multiselect("Select universities to compare", universities)
            
            if selected:
                # Load and compare data from selected universities
                st.write("Coming soon: Cross-university analytics")

if __name__ == "__main__":
    main()