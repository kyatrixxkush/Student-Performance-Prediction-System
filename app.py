# app.py - Complete Universal Student Prediction System (FIXED)
import streamlit as st
import pandas as pd
import numpy as np
import yaml
import joblib
import re
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION MANAGER
# ============================================

class ConfigManager:
    def __init__(self, config_dir="university_configs"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
    
    def save_config(self, config, filename):
        filepath = self.config_dir / filename
        with open(filepath, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        return filepath
    
    def load_config(self, university_id):
        filepath = self.config_dir / f"{university_id}.yaml"
        if filepath.exists():
            with open(filepath, 'r') as f:
                return yaml.safe_load(f)
        return None
    
    def list_universities(self):
        return [f.stem for f in self.config_dir.glob("*.yaml")]

# ============================================
# AUTO DETECTOR CLASS
# ============================================

class AutoDetector:
    @staticmethod
    def detect_assessment_columns(df):
        """Detect assessment columns with pattern matching"""
        
        patterns = {
            'cat': r'(?i)cat[_\s]*(\d+)',
            'quiz': r'(?i)quiz[_\s]*(\d+)',
            'assignment': r'(?i)assignment[_\s]*(\d+)',
            'midterm': r'(?i)midterm[_\s]*(\d+)',
            'week': r'(?i)week[_\s]*(\d+)',
            'project': r'(?i)project[_\s]*(\d+)',
            'presentation': r'(?i)presentation',
            'participation': r'(?i)participation',
            'attendance': r'(?i)attendance'
        }
        
        detected = {'assessments': [], 'possible_target': None}
        
        # Find target column
        for col in df.columns:
            col_lower = col.lower()
            if 'final_exam' in col_lower:
                detected['possible_target'] = col
                break
        
        if not detected['possible_target']:
            for col in df.columns:
                col_lower = col.lower()
                if 'final' in col_lower or 'exam' in col_lower:
                    detected['possible_target'] = col
                    break
        
        # Detect assessments
        for col in df.columns:
            if col == detected['possible_target']:
                continue
            
            col_lower = col.lower()
            matched = False
            
            for assess_type, pattern in patterns.items():
                match = re.search(pattern, col_lower)
                if match:
                    number = int(match.group(1)) if match.groups() else 0
                    suggested_name = f"{assess_type}{number}" if number > 0 else assess_type
                    
                    detected['assessments'].append({
                        'column': col,
                        'type': assess_type,
                        'number': number,
                        'suggested_name': suggested_name
                    })
                    matched = True
                    break
            
            # Generic numeric column
            if not matched and df[col].dtype in ['int64', 'float64']:
                if col_lower not in ['student_id', 'student_name', 'course', 'semester']:
                    detected['assessments'].append({
                        'column': col,
                        'type': 'assessment',
                        'number': 0,
                        'suggested_name': col.lower().replace('_', '').replace('score', '')
                    })
        
        return detected
    
    @staticmethod
    def infer_max_scores(df, assessment_columns):
        max_scores = {}
        for col in assessment_columns:
            values = df[col].dropna()
            if len(values) > 0:
                max_val = values.max()
                if max_val <= 10:
                    max_scores[col] = 10
                elif max_val <= 20:
                    max_scores[col] = 20
                elif max_val <= 30:
                    max_scores[col] = 30
                elif max_val <= 50:
                    max_scores[col] = 50
                elif max_val <= 100:
                    max_scores[col] = 100
                else:
                    max_scores[col] = int(np.ceil(max_val / 10) * 10)
            else:
                max_scores[col] = 100
        return max_scores
    
    @staticmethod
    def detect_target_column(df):
        for col in df.columns:
            col_lower = col.lower()
            if 'final_exam' in col_lower:
                return col
            if col_lower == 'final' or col_lower == 'exam':
                return col
            if 'final' in col_lower and 'exam' in col_lower:
                return col
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            return numeric_cols[-1]
        return None
    
    @staticmethod
    def detect_pass_threshold(df, target_col):
        if target_col and target_col in df.columns:
            values = df[target_col].dropna()
            if len(values) > 0:
                max_val = values.max()
                if max_val <= 60:
                    return 24
                elif max_val <= 100:
                    return 40
        return 40
    
    @staticmethod
    def generate_config_from_data(df, university_name="Detected_University"):
        detection = AutoDetector.detect_assessment_columns(df)
        target_col = AutoDetector.detect_target_column(df)
        
        assessment_cols = [a['column'] for a in detection['assessments'] if a['column'] != target_col]
        max_scores = AutoDetector.infer_max_scores(df, assessment_cols)
        
        assessments = {}
        
        for item in detection['assessments']:
            col = item['column']
            if col == target_col:
                continue
            
            name = item['suggested_name']
            
            # Set appropriate max score
            if 'cat' in item['type']:
                suggested_max = 20
            elif 'quiz' in item['type']:
                suggested_max = 10
            elif 'assignment' in item['type']:
                suggested_max = 10
            elif 'attendance' in item['type']:
                suggested_max = 100
            elif 'participation' in item['type']:
                suggested_max = 20
            else:
                suggested_max = max_scores.get(col, 100)
            
            assessments[name] = {
                'source_column': col,
                'max_score': suggested_max,
                'weight_in_final': 0.05
            }
        
        pass_threshold = AutoDetector.detect_pass_threshold(df, target_col)
        
        config = {
            'university': {
                'name': university_name,
                'id': university_name.lower().replace(' ', '_'),
                'auto_detected': True,
                'detection_date': datetime.now().isoformat()
            },
            'target_column': target_col,
            'pass_threshold': pass_threshold,
            'assessments': assessments,
            'metadata': {
                'total_students': len(df),
                'detected_assessments': len(assessment_cols)
            }
        }
        return config, detection

# ============================================
# DATA NORMALIZER
# ============================================

class DataNormalizer:
    @staticmethod
    def normalize_score(raw_score, max_score):
        if pd.isna(raw_score) or max_score <= 0:
            return np.nan
        return (raw_score / max_score) * 100
    
    @staticmethod
    def calculate_weighted_total(scores_dict, weights_dict):
        total, total_weight = 0, 0
        for assessment, score in scores_dict.items():
            if not pd.isna(score) and assessment in weights_dict:
                weight = weights_dict[assessment]
                total += score * weight
                total_weight += weight
        return total / total_weight if total_weight > 0 else np.nan

# ============================================
# UNIVERSAL PREDICTOR
# ============================================

class UniversalPredictor:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.scaler = None
        self.feature_cols = None
        self.normalizer = DataNormalizer()
    
    def process_data(self, df, has_target=False):
        assessments = self.config.get('assessments', {})
        features, weights = {}, {}
        
        for name, assess in assessments.items():
            source = assess.get('source_column')
            max_score = assess.get('max_score', 100)
            weight = assess.get('weight_in_final', 0.1)
            weights[name] = weight
            
            if source and source in df.columns:
                raw = df[source].values
                norm = np.array([self.normalizer.normalize_score(s, max_score) for s in raw])
                features[f'{name}_pct'] = norm
            else:
                features[f'{name}_pct'] = np.full(len(df), 0)
        
        weighted_totals = []
        for i in range(len(df)):
            scores = {name: features[f'{name}_pct'][i] for name in assessments.keys()}
            weighted_totals.append(self.normalizer.calculate_weighted_total(scores, weights))
        features['weighted_total'] = np.array(weighted_totals)
        
        X = pd.DataFrame(features).fillna(0)
        
        if has_target:
            target_col = self.config.get('target_column')
            if target_col and target_col in df.columns:
                return X, df[target_col].values
            else:
                raise ValueError(f"Target column '{target_col}' not found in training data")
        else:
            return X
    
    def train(self, df):
        X, y = self.process_data(df, has_target=True)
        valid = ~pd.isna(y)
        X = X[valid]
        y = y[valid]
        
        if len(X) == 0:
            raise ValueError("No valid training data")
        
        self.feature_cols = X.columns.tolist()
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_scaled, y)
        return self.model
    
    def predict(self, df):
        X = self.process_data(df, has_target=False)
        
        for col in self.feature_cols:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_cols]
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        
        result_df = df.copy()
        result_df['predicted_score'] = np.round(predictions, 1)
        
        threshold = self.config.get('pass_threshold', 40)
        
        result_df['risk_category'] = pd.cut(
            result_df['predicted_score'],
            bins=[0, threshold, threshold + 20, 100],
            labels=['🔴 High Risk', '🟡 Medium Risk', '🟢 Low Risk']
        )
        
        def get_rec(row):
            risk = row['risk_category']
            if 'High Risk' in risk:
                return "⚠️ At risk of failing. Seek academic support immediately."
            elif 'Medium Risk' in risk:
                return "📚 On track but needs improvement. Focus on weak areas."
            return "✅ Good progress. Maintain current study habits."
        
        result_df['recommendation'] = result_df.apply(get_rec, axis=1)
        
        if hasattr(self.model, 'estimators_'):
            tree_preds = np.array([tree.predict(X_scaled) for tree in self.model.estimators_])
            std = tree_preds.std(axis=0)
            result_df['confidence'] = np.round(1 - (std / 100), 2)
            result_df['confidence'] = result_df['confidence'].clip(0.5, 0.95)
        else:
            result_df['confidence'] = 0.8
        
        return result_df

# ============================================
# STUDENT PROFILE FUNCTION
# ============================================

def show_student_profile(student_data, results_df):
    st.markdown(f"## 👨‍🎓 Student Profile: {student_data.get('student_name', 'Unknown')}")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Student ID", student_data.get('student_id', 'N/A'))
    with col2:
        st.metric("Course", student_data.get('course', 'N/A'))
    with col3:
        st.metric("Predicted Score", f"{student_data['predicted_score']:.1f}%")
    with col4:
        st.metric("Risk Level", student_data.get('risk_category', 'N/A'))
    
    st.markdown("---")
    
    assessment_cols = [col for col in results_df.columns if 'pct' in col and col != 'weighted_total']
    
    if assessment_cols:
        st.subheader("Assessment Scores")
        scores_data = []
        for col in assessment_cols[:10]:
            if col in student_data and pd.notna(student_data[col]):
                score = student_data[col]
                status = "✅" if score >= 70 else "📘" if score >= 50 else "⚠️" if score >= 40 else "❌"
                scores_data.append({'Assessment': col.replace('_pct', '').upper(), 'Score': f"{score:.1f}%", 'Status': status})
        
        if scores_data:
            st.dataframe(pd.DataFrame(scores_data), use_container_width=True)
    
    st.info(f"📋 **Recommendation:** {student_data['recommendation']}")

# ============================================
# DASHBOARD
# ============================================

def show_dashboard(results_df, university_name):
    st.markdown(f"## 📊 {university_name} - Performance Dashboard")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Students", len(results_df))
    with col2:
        high_risk = len(results_df[results_df['risk_category'] == '🔴 High Risk'])
        st.metric("High Risk", high_risk)
    with col3:
        avg_score = results_df['predicted_score'].mean()
        st.metric("Avg Score", f"{avg_score:.1f}%")
    with col4:
        pass_rate = (results_df['predicted_score'] >= 40).mean() * 100
        st.metric("Predicted Pass Rate", f"{pass_rate:.1f}%")
    
    st.markdown("---")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "👨‍🎓 Student List", "👤 Student Profile", "📋 Reports"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            risk_counts = results_df['risk_category'].value_counts()
            fig = px.pie(values=risk_counts.values, names=risk_counts.index, title="Risk Distribution", hole=0.3)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(results_df, x='predicted_score', nbins=20, title="Score Distribution")
            fig.add_vline(x=40, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        display_cols = ['student_name', 'predicted_score', 'risk_category', 'recommendation']
        available = [c for c in display_cols if c in results_df.columns]
        st.dataframe(results_df[available], use_container_width=True)
        csv = results_df.to_csv(index=False)
        st.download_button("📥 Download CSV", csv, "predictions.csv")
    
    with tab3:
        if 'student_name' in results_df.columns:
            names = results_df['student_name'].dropna().tolist()
            if names:
                selected = st.selectbox("Select Student", names)
                if selected:
                    student = results_df[results_df['student_name'] == selected].iloc[0]
                    show_student_profile(student, results_df)
    
    with tab4:
        high_risk = results_df[results_df['risk_category'] == '🔴 High Risk']
        if len(high_risk) > 0:
            st.warning(f"⚠️ {len(high_risk)} students need immediate intervention")
            st.dataframe(high_risk[['student_name', 'predicted_score', 'recommendation']], use_container_width=True)
        else:
            st.success("✅ No high-risk students")

# ============================================
# AUTO CONFIGURATION UI (ONLY ONE!)
# ============================================

def auto_config_ui(manager):
    st.subheader("🤖 Auto-Detect Configuration from Data")
    st.markdown("Upload your historical data - the system will automatically detect assessments")
    
    uploaded_file = st.file_uploader("Upload Historical Student Data (CSV)", type=['csv'], key="auto_upload")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded {len(df)} students with {len(df.columns)} columns")
        
        with st.expander("Preview uploaded data"):
            st.dataframe(df.head())
            st.write("**Column names found:**")
            for col in df.columns:
                st.write(f"- `{col}`")
        
        uni_name = st.text_input("University Name", value="Zetech University")
        
        if st.button("🔍 Generate Configuration", type="primary"):
            config, detection = AutoDetector.generate_config_from_data(df, uni_name)
            st.session_state['temp_config'] = config
            st.session_state['temp_df'] = df
            st.session_state['config_generated'] = True
            st.rerun()
        
        if st.session_state.get('config_generated', False):
            config = st.session_state['temp_config']
            df = st.session_state['temp_df']
            
            st.subheader("📝 Edit Configuration")
            
            col1, col2 = st.columns(2)
            with col1:
                target_options = df.columns.tolist()
                default_target = config['target_column'] if config['target_column'] in target_options else target_options[0]
                new_target = st.selectbox(
                    "Target Column (Final Exam)", 
                    options=target_options,
                    index=target_options.index(default_target) if default_target in target_options else 0
                )
                new_threshold = st.slider("Passing Threshold", 0, 100, config['pass_threshold'])
            
            with col2:
                total_weight = sum(a['weight_in_final'] for a in config['assessments'].values())
                st.metric("📊 Total Assessment Weight", f"{total_weight:.4f} ({total_weight*100:.1f}%)")
                st.caption(f"Final exam weight: {(1-total_weight)*100:.1f}%")
            
            st.markdown("---")
            
            # Preset buttons
            st.subheader("🎯 Quick Weight Presets")
            col1, col2, col3, col4 = st.columns(4)
            
            def apply_preset(weight_type):
                config = st.session_state['temp_config']
                assessments = config['assessments']
                
                cat_count = len([k for k in assessments.keys() if 'cat' in k.lower()])
                quiz_count = len([k for k in assessments.keys() if 'quiz' in k.lower()])
                assign_count = len([k for k in assessments.keys() if 'assignment' in k.lower()])
                
                if weight_type == "zetech":
                    if cat_count > 0:
                        cat_weight = 0.20 / cat_count
                        for name in assessments:
                            if 'cat' in name.lower():
                                assessments[name]['weight_in_final'] = round(cat_weight, 4)
                    if assign_count > 0:
                        assign_weight = 0.10 / assign_count
                        for name in assessments:
                            if 'assignment' in name.lower():
                                assessments[name]['weight_in_final'] = round(assign_weight, 4)
                    if quiz_count > 0:
                        quiz_weight = 0.10 / quiz_count
                        for name in assessments:
                            if 'quiz' in name.lower():
                                assessments[name]['weight_in_final'] = round(quiz_weight, 4)
                    st.toast("✅ Applied Zetech weights", icon="🎯")
                
                elif weight_type == "equal":
                    equal_weight = 0.40 / len(assessments)
                    for name in assessments:
                        assessments[name]['weight_in_final'] = round(equal_weight, 4)
                    st.toast(f"✅ Equal weights: {equal_weight:.4f} each", icon="⚖️")
                
                st.session_state['temp_config']['assessments'] = assessments
                st.rerun()
            
            with col1:
                if st.button("🎯 Zetech Standard", key="preset_zetech", use_container_width=True):
                    apply_preset("zetech")
            
            with col2:
                if st.button("⚖️ Equal Weights", key="preset_equal", use_container_width=True):
                    apply_preset("equal")
            
            st.markdown("---")
            
            # Individual assessment weights
            st.subheader("⚙️ Individual Assessment Weights")
            
            current_assessments = st.session_state['temp_config']['assessments']
            updated_assessments = {}
            
            for name in sorted(current_assessments.keys()):
                assess = current_assessments[name]
                
                col1, col2, col3, col4 = st.columns([2, 1.5, 1.5, 2])
                
                with col1:
                    st.markdown(f"**{name}**")
                    st.caption(f"Source: {assess['source_column']}")
                
                with col2:
                    new_max = st.number_input(
                        "Max Score", min_value=1, value=int(assess['max_score']), 
                        key=f"max_{name}", label_visibility="collapsed"
                    )
                
                with col3:
                    new_weight = st.slider(
                        "Weight", min_value=0.0, max_value=1.0, 
                        value=assess['weight_in_final'], step=0.005,
                        key=f"weight_{name}", format="%.4f", label_visibility="collapsed"
                    )
                
                with col4:
                    st.metric("", f"{new_weight*100:.1f}%")
                
                updated_assessments[name] = {
                    'source_column': assess['source_column'],
                    'max_score': new_max,
                    'weight_in_final': new_weight
                }
                st.markdown("---")
            
            updated_config = config.copy()
            updated_config['target_column'] = new_target
            updated_config['pass_threshold'] = new_threshold
            updated_config['assessments'] = updated_assessments
            
            total_w = sum(a['weight_in_final'] for a in updated_assessments.values())
            
            st.subheader("📊 Weight Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Assessment Weight", f"{total_w:.4f} ({total_w*100:.1f}%)")
            with col2:
                st.metric("Final Exam Weight", f"{(1-total_w):.4f} ({(1-total_w)*100:.1f}%)")
            with col3:
                st.metric("GRAND TOTAL", "1.0000 (100.0%)")
            
            if st.button("💾 Save Configuration", type="primary", use_container_width=True):
                manager.save_config(updated_config, f"{updated_config['university']['id']}.yaml")
                st.success(f"✅ Configuration saved")
                st.balloons()
                st.session_state['config_generated'] = False
                st.rerun()

# ============================================
# MANUAL CONFIGURATION UI
# ============================================

def manual_config_ui(manager):
    st.subheader("📝 Manual Configuration")
    
    uni_name = st.text_input("University Name", key="manual_uni_name")
    uni_id = st.text_input("University ID", uni_name.lower().replace(' ', '_'), key="manual_uni_id")
    target_col = st.text_input("Target Column", key="manual_target")
    pass_threshold = st.slider("Passing Threshold (%)", 0, 100, 40, key="manual_threshold")
    
    if 'assessments' not in st.session_state:
        st.session_state.assessments = []
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        name = st.text_input("Name", key="name", placeholder="cat1")
    with col2:
        source = st.text_input("Source Column", key="source", placeholder="CAT1")
    with col3:
        max_score = st.number_input("Max Score", min_value=1, value=100, key="max")
    with col4:
        weight = st.number_input("Weight", min_value=0.0, max_value=1.0, value=0.1, step=0.05, key="weight")
    
    if st.button("➕ Add Assessment"):
        if name and source:
            st.session_state.assessments.append({'name': name, 'source': source, 'max_score': max_score, 'weight': weight})
            st.rerun()
    
    if st.session_state.assessments:
        total = sum(a['weight'] for a in st.session_state.assessments)
        for a in st.session_state.assessments:
            st.write(f"- {a['name']}: {a['source']} (max:{a['max_score']}, weight:{a['weight']})")
        st.write(f"**Total Weight: {total:.2f}**")
    
    if st.button("💾 Save Configuration", type="primary") and uni_name and uni_id:
        assessments = {}
        for a in st.session_state.assessments:
            assessments[a['name']] = {
                'source_column': a['source'],
                'max_score': a['max_score'],
                'weight_in_final': a['weight']
            }
        config = {
            'university': {'name': uni_name, 'id': uni_id},
            'target_column': target_col,
            'pass_threshold': pass_threshold,
            'assessments': assessments
        }
        manager.save_config(config, f"{uni_id}.yaml")
        st.success(f"Configuration saved for {uni_name}")
        st.session_state.assessments = []

# ============================================
# PREDICTION UI
# ============================================

def prediction_ui(manager):
    st.subheader("🔮 Make Predictions")
    
    universities = manager.list_universities()
    if not universities:
        st.warning("No universities configured. Go to Configure tab first.")
        return
    
    selected = st.selectbox("Select University", universities)
    config = manager.load_config(selected)
    
    if config:
        st.write(f"**University:** {config['university']['name']}")
        st.write(f"**Target Column:** {config.get('target_column', 'Not set')}")
        
        with st.expander("View Configuration"):
            for name, assess in config.get('assessments', {}).items():
                st.write(f"- {name}: {assess['source_column']} (max: {assess['max_score']}, weight: {assess['weight_in_final']})")
        
        st.markdown("---")
        
        # Step 1: Training
        st.markdown("### 📚 Step 1: Train Model (Use data WITH final exam scores)")
        
        train_file = st.file_uploader("Upload Training Data (CSV with final exam)", type=['csv'], key="train_file")
        
        if train_file:
            train_df = pd.read_csv(train_file)
            st.write("Training Data Preview:")
            st.dataframe(train_df.head())
            
            with st.expander("Show all columns in training data"):
                for col in train_df.columns:
                    st.write(f"- '{col}'")
            
            if st.button("🏋️ Train Model", type="primary", key="train_btn"):
                with st.spinner("Training model..."):
                    try:
                        predictor = UniversalPredictor(config)
                        predictor.train(train_df)
                        st.session_state['trained_predictor'] = predictor
                        st.session_state['model_trained'] = True
                        st.session_state['university_name'] = config['university']['name']
                        st.success("✅ Model trained successfully!")
                        st.balloons()
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
        
        st.markdown("---")
        
        # Step 2: Prediction
        st.markdown("### 🔮 Step 2: Make Predictions (Use data WITHOUT final exam scores)")
        
        if not st.session_state.get('model_trained', False):
            st.info("⚠️ Please train the model first")
        else:
            st.success("✅ Model is ready!")
            
            predict_file = st.file_uploader("Upload Prediction Data (CSV without final exam)", type=['csv'], key="predict_file")
            
            if predict_file:
                predict_df = pd.read_csv(predict_file)
                st.write("Prediction Data Preview:")
                st.dataframe(predict_df.head())
                
                if st.button("🎯 Predict Final Exam Scores", type="primary", key="predict_btn"):
                    with st.spinner("Making predictions..."):
                        try:
                            predictor = st.session_state['trained_predictor']
                            results = predictor.predict(predict_df)
                            st.session_state['results'] = results
                            st.success("✅ Predictions complete!")
                            st.balloons()
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
        
        if 'results' in st.session_state:
            st.markdown("---")
            show_dashboard(st.session_state['results'], st.session_state.get('university_name', 'University'))
            csv = st.session_state['results'].to_csv(index=False)
            st.download_button("📥 Download Predictions", csv, f"{selected}_predictions.csv", "text/csv")

# ============================================
# MAIN APP
# ============================================

def main():
    st.set_page_config(page_title="Universal Student Prediction", page_icon="🌍", layout="wide")
    
    st.title("🌍 Universal Student Performance Prediction System")
    st.markdown("*Upload historical data - Auto-detect assessments - Get predictions*")
    st.markdown("---")
    
    manager = ConfigManager()
    
    page = st.sidebar.radio("Navigation", ["🏠 Home", "⚙️ Configure", "🔮 Predict"])
    
    if page == "🏠 Home":
        st.markdown("""
        ### Welcome to the Universal Student Prediction System!
        
        **Quick Start:**
        1. Go to **Configure** tab
        2. Upload your historical data (with final exam scores)
        3. Review and adjust weights
        4. Save configuration
        5. Go to **Predict** tab
        6. Upload new data (without final exam scores)
        7. Get predictions!
        """)
        
        unis = manager.list_universities()
        st.info(f"📊 {len(unis)} university(ies) configured")
    
    elif page == "⚙️ Configure":
        config_method = st.radio("Configuration Method", ["🤖 Auto-Detect from Data", "📝 Manual Configuration"])
        if config_method == "🤖 Auto-Detect from Data":
            auto_config_ui(manager)
        else:
            manual_config_ui(manager)
    
    elif page == "🔮 Predict":
        prediction_ui(manager)
    
    st.markdown("---")
    st.markdown("<div style='text-align: center; color: gray;'>Universal Student Prediction System</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()