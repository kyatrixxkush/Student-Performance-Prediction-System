# prediction_model.py - COMPLETE FIXED VERSION
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Load data
print("="*60)
print("🎓 ZETECH UNIVERSITY - STUDENT PERFORMANCE PREDICTION SYSTEM")
print("="*60)

# Load datasets
train_df = pd.read_csv('zetech_semester1_2025_complete.csv')
predict_df = pd.read_csv('zetech_semester2_2025_to_predict.csv')

print(f"\n📊 Training Data: {len(train_df)} students (with final exam scores)")
print(f"📊 Prediction Data: {len(predict_df)} students (need final exam prediction)")

# ============================================
# 1. DATA PREPROCESSING
# ============================================
print("\n" + "="*60)
print("1. DATA PREPROCESSING")
print("="*60)

def preprocess_data(df, is_training=True):
    """Prepare data for modeling with proper NaN handling"""
    df_processed = df.copy()
    
    print(f"\n   Initial missing values: {df_processed.isnull().sum().sum()}")
    
    # Handle missing values for numeric columns
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
    
    # Fill numeric missing values with median
    for col in numeric_cols:
        if df_processed[col].isnull().any():
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)
            print(f"   Filled {col} missing with median: {median_val:.1f}")
    
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = ['course', 'fees_status']
    
    for col in categorical_cols:
        if col in df_processed.columns:
            # Fill missing categorical with mode
            if df_processed[col].isnull().any():
                mode_val = df_processed[col].mode()[0]
                df_processed[col].fillna(mode_val, inplace=True)
            
            le = LabelEncoder()
            df_processed[col] = df_processed[col].astype(str)
            df_processed[col] = le.fit_transform(df_processed[col])
            label_encoders[col] = le
    
    # Create additional features
    # Average of CATs
    cat_cols = ['cat1_score', 'cat2_score', 'cat3_score']
    if all(col in df_processed.columns for col in cat_cols):
        df_processed['avg_cat_score'] = df_processed[cat_cols].mean(axis=1)
    
    # Average of assignments
    assign_cols = ['assignment1_score', 'assignment2_score']
    if all(col in df_processed.columns for col in assign_cols):
        df_processed['avg_assignment_score'] = df_processed[assign_cols].mean(axis=1)
    
    # Average of quizzes
    quiz_cols = [f'quiz_{i}_score' for i in range(1, 11)]
    existing_quizzes = [col for col in quiz_cols if col in df_processed.columns]
    if existing_quizzes:
        df_processed['avg_quiz_score'] = df_processed[existing_quizzes].mean(axis=1)
        df_processed['quiz_consistency'] = df_processed[existing_quizzes].std(axis=1)
        # Fill NaN in quiz_consistency (when all quizzes same score)
        df_processed['quiz_consistency'].fillna(0, inplace=True)
    
    # Early vs late performance
    if 'cat1_score' in df_processed.columns and 'cat3_score' in df_processed.columns:
        df_processed['improvement_rate'] = df_processed['cat3_score'] - df_processed['cat1_score']
    
    # Engagement score (attendance + assignments)
    if 'attendance_rate' in df_processed.columns and 'avg_assignment_score' in df_processed.columns:
        df_processed['engagement_score'] = (
            df_processed['attendance_rate'] * 0.4 + 
            df_processed['avg_assignment_score'] * 0.6
        )
    
    # Select features for modeling
    feature_cols = [
        'attendance_rate',
        'cat1_score', 'cat2_score', 'cat3_score',
        'assignment1_score', 'assignment2_score',
        'course', 'fees_status'
    ]
    
    # Add engineered features if they exist
    engineered_features = ['avg_cat_score', 'avg_assignment_score', 'avg_quiz_score', 
                          'quiz_consistency', 'improvement_rate', 'engagement_score']
    for feat in engineered_features:
        if feat in df_processed.columns:
            feature_cols.append(feat)
    
    # Add individual quizzes
    for i in range(1, 11):
        quiz_col = f'quiz_{i}_score'
        if quiz_col in df_processed.columns:
            feature_cols.append(quiz_col)
    
    # Prepare feature matrix
    X = df_processed[feature_cols].copy()
    
    # Final check: fill any remaining NaN with 0
    if X.isnull().any().any():
        print(f"   Warning: Still have {X.isnull().sum().sum()} missing values, filling with 0")
        X.fillna(0, inplace=True)
    
    if is_training:
        y = df_processed['final_exam_score'].copy()
        # Fill any NaN in target with median
        if y.isnull().any():
            y.fillna(y.median(), inplace=True)
        return X, y, feature_cols, label_encoders
    else:
        return X, feature_cols

# Preprocess training data
X_train_full, y_train_full, feature_cols, encoders = preprocess_data(train_df, is_training=True)

print(f"\n✅ Features selected: {len(feature_cols)}")
print(f"✅ No missing values in features: {not X_train_full.isnull().any().any()}")
print(f"✅ No missing values in target: {not y_train_full.isnull().any()}")

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42
)

print(f"\n📊 Data Split:")
print(f"   Training: {len(X_train)} students")
print(f"   Validation: {len(X_val)} students")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# ============================================
# 2. TRAIN MULTIPLE MODELS
# ============================================
print("\n" + "="*60)
print("2. TRAINING PREDICTION MODELS")
print("="*60)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=0.01),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    try:
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Predict on validation
        y_pred = model.predict(X_val_scaled)
        
        # Calculate metrics
        mae = mean_absolute_error(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
        
        results[name] = {
            'model': model,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'CV_Mean': cv_scores.mean(),
            'CV_Std': cv_scores.std()
        }
        
        print(f"\n{name}:")
        print(f"   MAE: {mae:.2f} points")
        print(f"   RMSE: {rmse:.2f} points")
        print(f"   R² Score: {r2:.3f}")
        print(f"   CV R²: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
    except Exception as e:
        print(f"\n{name}: Failed - {str(e)}")

# Select best model
if results:
    best_model_name = max(results, key=lambda x: results[x]['R2'])
    best_model = results[best_model_name]['model']
    print(f"\n🏆 BEST MODEL: {best_model_name}")
    print(f"   R² Score: {results[best_model_name]['R2']:.3f}")
    print(f"   MAE: {results[best_model_name]['MAE']:.2f} points")
else:
    print("\n❌ No models trained successfully!")
    exit()

# ============================================
# 3. FEATURE IMPORTANCE ANALYSIS
# ============================================
print("\n" + "="*60)
print("3. FEATURE IMPORTANCE ANALYSIS")
print("="*60)

if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    for i, row in feature_importance.head(10).iterrows():
        print(f"   {row['Feature']:25} {row['Importance']:.3f}")
elif hasattr(best_model, 'coef_'):
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': best_model.coef_
    }).sort_values('Coefficient', ascending=False)
    
    print("\nTop 10 Most Important Features (by coefficient):")
    for i, row in feature_importance.head(10).iterrows():
        print(f"   {row['Feature']:25} {row['Coefficient']:.3f}")

# ============================================
# 4. PREDICT ON SEMESTER 2 DATA
# ============================================
print("\n" + "="*60)
print("4. PREDICTING SEMESTER 2 FINAL EXAM SCORES")
print("="*60)

# Preprocess prediction data
X_predict, _ = preprocess_data(predict_df, is_training=False)

# Ensure same columns as training
for col in feature_cols:
    if col not in X_predict.columns:
        X_predict[col] = 0

X_predict = X_predict[feature_cols]

# Fill any NaN in prediction data
X_predict.fillna(0, inplace=True)

# Scale and predict
X_predict_scaled = scaler.transform(X_predict)
predictions = best_model.predict(X_predict_scaled)

# Add predictions to dataframe
predict_df['predicted_final_score'] = np.round(predictions, 1)
predict_df['confidence_interval'] = np.round(np.abs(predictions - y_train_full.mean()) / 10, 2)

# Categorize risk
predict_df['risk_category'] = pd.cut(
    predict_df['predicted_final_score'],
    bins=[0, 40, 60, 100],
    labels=['High Risk', 'Medium Risk', 'Low Risk']
)

# Add recommendations
def get_recommendation(row):
    if pd.isna(row['risk_category']):
        return "⚠️ Data incomplete. Please check student records."
    elif row['risk_category'] == 'High Risk':
        if row.get('attendance_rate', 0) < 70:
            return "⚠️ CRITICAL: Improve attendance immediately. Meet with academic advisor."
        elif row.get('cat1_score', 0) < 40:
            return "⚠️ CRITICAL: Weak CAT1 performance. Need intensive tutoring."
        else:
            return "⚠️ At risk of failing. Seek academic support immediately."
    elif row['risk_category'] == 'Medium Risk':
        if row.get('cat2_score', 0) < 50:
            return "📚 Improve CAT2/3 scores. Attend extra tutorials."
        elif row.get('assignment1_score', 0) < 50:
            return "📝 Focus on improving assignment quality."
        else:
            return "🎯 On track but needs improvement. Focus on weak areas."
    else:
        if row['predicted_final_score'] > 70:
            return "✅ Excellent progress! Maintain current study habits."
        else:
            return "✅ Good progress. Keep consistent with studies."

predict_df['recommendation'] = predict_df.apply(get_recommendation, axis=1)

# ============================================
# 5. SAVE RESULTS
# ============================================
print("\n" + "="*60)
print("5. SAVING PREDICTIONS")
print("="*60)

# Save predictions
predict_df.to_csv('zetech_semester2_predictions.csv', index=False)
print("✅ Saved: zetech_semester2_predictions.csv")

# Save model and preprocessing objects
import joblib
joblib.dump(best_model, 'best_prediction_model.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')
joblib.dump(feature_cols, 'feature_columns.pkl')
joblib.dump(encoders, 'label_encoders.pkl')
print("✅ Saved: best_prediction_model.pkl")
print("✅ Saved: feature_scaler.pkl")
print("✅ Saved: feature_columns.pkl")

# ============================================
# 6. SUMMARY REPORT
# ============================================
print("\n" + "="*60)
print("6. PREDICTION SUMMARY")
print("="*60)

print(f"\n📊 Overall Predictions:")
print(f"   Average Predicted Score: {predict_df['predicted_final_score'].mean():.1f}")
print(f"   Median Predicted Score: {predict_df['predicted_final_score'].median():.1f}")
print(f"   Std Deviation: {predict_df['predicted_final_score'].std():.1f}")

print(f"\n🎯 Risk Distribution:")
risk_dist = predict_df['risk_category'].value_counts()
for risk, count in risk_dist.items():
    pct = (count/len(predict_df))*100
    print(f"   {risk}: {count} students ({pct:.1f}%)")

print(f"\n📈 By Course:")
course_summary = predict_df.groupby('course').agg({
    'predicted_final_score': ['mean', 'count'],
    'risk_category': lambda x: (x == 'High Risk').sum()
}).round(1)
course_summary.columns = ['Avg_Predicted_Score', 'Students', 'High_Risk_Count']
print(course_summary.to_string())

# High risk students
high_risk_students = predict_df[predict_df['risk_category'] == 'High Risk']
print(f"\n🚨 HIGH RISK STUDENTS NEEDING IMMEDIATE INTERVENTION: {len(high_risk_students)}")
if len(high_risk_students) > 0:
    print("\nTop 10 High Risk Students:")
    print(high_risk_students[['student_name', 'student_id', 'course', 
                              'predicted_final_score', 'attendance_rate', 
                              'cat1_score', 'recommendation']].head(10).to_string(index=False))

# Export high risk list
high_risk_students.to_csv('high_risk_intervention_list.csv', index=False)
print(f"\n✅ Exported high risk list to: high_risk_intervention_list.csv")

print("\n" + "="*60)
print("✅ PREDICTION COMPLETE!")
print("="*60)

# Display sample predictions
print("\n📋 Sample Predictions (First 10 students):")
sample_cols = ['student_name', 'course', 'predicted_final_score', 'risk_category', 'recommendation']
print(predict_df[sample_cols].head(10).to_string(index=False))