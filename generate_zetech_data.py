# generate_zetech_data.py
import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Number of students
N_STUDENTS = 200

# Student names (Kenyan names for realism)
first_names = ['James', 'Mary', 'John', 'Grace', 'David', 'Faith', 'Joseph', 'Esther', 
               'Peter', 'Catherine', 'Paul', 'Ann', 'Stephen', 'Lucy', 'Michael', 'Jane',
               'Francis', 'Monica', 'Patrick', 'Alice', 'Kennedy', 'Sharon', 'Brian', 'Martha']
last_names = ['Kamau', 'Otieno', 'Muthoni', 'Ochieng', 'Njeri', 'Wanjiku', 'Okoth', 'Chebet',
              'Maina', 'Akinyi', 'Kipchoge', 'Atieno', 'Mwangi', 'Adhiambo', 'Odhiambo', 'Ndegwa']

def generate_student_data():
    """Generate realistic student performance data with correlations"""
    
    # Base ability level (correlates with all assessments)
    ability = np.random.beta(2, 2, N_STUDENTS) * 100  # Range 0-100, centered around 50
    
    # Add socioeconomic factor (affects fees and slightly affects performance)
    socioeconomic = np.random.beta(2, 3, N_STUDENTS) * 100
    fees_status = np.where(socioeconomic > 70, 'paid', 
                          np.where(socioeconomic > 30, 'partial', 'pending'))
    
    # Attendance rate (correlated with ability)
    attendance = np.clip(ability * 0.6 + np.random.normal(0, 15, N_STUDENTS), 40, 100)
    attendance = np.round(attendance, 1)
    
    # Generate assessments with increasing difficulty (CAT3 harder than CAT1)
    cat1 = np.clip(ability * 0.7 + np.random.normal(0, 12, N_STUDENTS), 0, 100)
    cat2 = np.clip(ability * 0.75 + np.random.normal(0, 11, N_STUDENTS), 0, 100)
    cat3 = np.clip(ability * 0.65 + np.random.normal(0, 13, N_STUDENTS), 0, 100)  # Harder
    
    # Assignments
    assignment1 = np.clip(ability * 0.8 + np.random.normal(0, 10, N_STUDENTS), 0, 100)
    assignment2 = np.clip(ability * 0.85 + np.random.normal(0, 9, N_STUDENTS), 0, 100)
    
    # 10 quizzes - some easier, some harder
    quizzes = []
    quiz_difficulties = [0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35]  # Progressive difficulty
    for i, difficulty in enumerate(quiz_difficulties):
        quiz_score = np.clip(ability * difficulty + np.random.normal(0, 15, N_STUDENTS), 0, 100)
        quizzes.append(np.round(quiz_score, 1))
    
    # Final exam (what we're predicting) - strongest correlation with ability
    final_exam = np.clip(ability * 0.9 + np.random.normal(0, 8, N_STUDENTS), 0, 100)
    final_exam = np.round(final_exam, 1)
    
    # Create student IDs and names
    student_ids = [f"ZET/{random.choice(['CS','ENG','BUS','IT'])}/{str(i).zfill(3)}" for i in range(1, N_STUDENTS+1)]
    student_names = [f"{random.choice(first_names)} {random.choice(last_names)}" for _ in range(N_STUDENTS)]
    
    # Courses (distribution across departments)
    courses = []
    for _ in range(N_STUDENTS):
        if random.random() < 0.4:
            courses.append(random.choice(['Data Structures', 'Algorithms', 'Programming']))
        elif random.random() < 0.7:
            courses.append(random.choice(['Thermodynamics', 'Circuit Analysis', 'Mechanics']))
        else:
            courses.append(random.choice(['Financial Accounting', 'Marketing', 'Economics']))
    
    # Semester
    semester = "Semester 1, 2025"
    
    # Create dataframe
    data = {
        'student_id': student_ids,
        'student_name': student_names,
        'course': courses,
        'semester': semester,
        'attendance_rate': attendance,
        'fees_status': fees_status,
        'cat1_score': np.round(cat1, 1),
        'cat2_score': np.round(cat2, 1),
        'cat3_score': np.round(cat3, 1),
        'assignment1_score': np.round(assignment1, 1),
        'assignment2_score': np.round(assignment2, 1),
        'final_exam_score': final_exam,
    }
    
    # Add quizzes
    for i in range(1, 11):
        data[f'quiz_{i}_score'] = quizzes[i-1]
    
    return pd.DataFrame(data)

def generate_prediction_data():
    """Generate data for the next semester WITHOUT final exam scores"""
    
    # Similar structure but with slight improvements/declines
    ability = np.random.beta(2, 2, N_STUDENTS) * 100
    
    # Slight correlation with previous semester (if we had it, but for synthetic, random)
    socioeconomic = np.random.beta(2, 3, N_STUDENTS) * 100
    fees_status = np.where(socioeconomic > 70, 'paid', 
                          np.where(socioeconomic > 30, 'partial', 'pending'))
    
    attendance = np.clip(ability * 0.6 + np.random.normal(0, 15, N_STUDENTS), 40, 100)
    attendance = np.round(attendance, 1)
    
    # Generate assessments for new semester
    cat1 = np.clip(ability * 0.72 + np.random.normal(0, 12, N_STUDENTS), 0, 100)
    cat2 = np.clip(ability * 0.78 + np.random.normal(0, 11, N_STUDENTS), 0, 100)
    cat3 = np.clip(ability * 0.68 + np.random.normal(0, 13, N_STUDENTS), 0, 100)
    
    assignment1 = np.clip(ability * 0.82 + np.random.normal(0, 10, N_STUDENTS), 0, 100)
    assignment2 = np.clip(ability * 0.87 + np.random.normal(0, 9, N_STUDENTS), 0, 100)
    
    # New semester quizzes
    quizzes = []
    quiz_difficulties = [0.78, 0.73, 0.68, 0.63, 0.58, 0.53, 0.48, 0.43, 0.38, 0.33]
    for i, difficulty in enumerate(quiz_difficulties):
        quiz_score = np.clip(ability * difficulty + np.random.normal(0, 15, N_STUDENTS), 0, 100)
        quizzes.append(np.round(quiz_score, 1))
    
    # No final exam score in this dataset (to be predicted)
    
    student_ids = [f"ZET/{random.choice(['CS','ENG','BUS','IT'])}/{str(i).zfill(3)}" for i in range(1, N_STUDENTS+1)]
    student_names = [f"{random.choice(first_names)} {random.choice(last_names)}" for _ in range(N_STUDENTS)]
    
    courses = []
    for _ in range(N_STUDENTS):
        if random.random() < 0.4:
            courses.append(random.choice(['Data Structures', 'Algorithms', 'Programming']))
        elif random.random() < 0.7:
            courses.append(random.choice(['Thermodynamics', 'Circuit Analysis', 'Mechanics']))
        else:
            courses.append(random.choice(['Financial Accounting', 'Marketing', 'Economics']))
    
    semester = "Semester 2, 2025"
    
    data = {
        'student_id': student_ids,
        'student_name': student_names,
        'course': courses,
        'semester': semester,
        'attendance_rate': attendance,
        'fees_status': fees_status,
        'cat1_score': np.round(cat1, 1),
        'cat2_score': np.round(cat2, 1),
        'cat3_score': np.round(cat3, 1),
        'assignment1_score': np.round(assignment1, 1),
        'assignment2_score': np.round(assignment2, 1),
    }
    
    # Add quizzes
    for i in range(1, 11):
        data[f'quiz_{i}_score'] = quizzes[i-1]
    
    return pd.DataFrame(data)

def add_realistic_patterns(df):
    """Add realistic patterns like missing data, outliers, etc."""
    
    # Add some missing values (2% of data randomly)
    for col in df.select_dtypes(include=[np.number]).columns:
        missing_idx = np.random.choice(df.index, size=int(len(df)*0.02), replace=False)
        df.loc[missing_idx, col] = np.nan
    
    # Add some extreme cases (very low performers)
    low_performers = np.random.choice(df.index, size=15, replace=False)
    for col in ['cat1_score', 'cat2_score', 'cat3_score', 'assignment1_score', 'assignment2_score']:
        if col in df.columns:
            df.loc[low_performers, col] = df.loc[low_performers, col] * 0.3
    
    # Add some high performers
    high_performers = np.random.choice(df.index, size=10, replace=False)
    for col in ['cat1_score', 'cat2_score', 'cat3_score', 'assignment1_score', 'assignment2_score']:
        if col in df.columns:
            df.loc[high_performers, col] = np.clip(df.loc[high_performers, col] * 1.2, 0, 100)
    
    # Ensure scores are within bounds
    for col in df.select_dtypes(include=[np.number]).columns:
        if 'score' in col:
            df[col] = df[col].clip(0, 100)
    
    return df

# Generate the datasets
print("📊 Generating Zetech University synthetic data...")
print("="*50)

# Training data (Semester 1 with final exam scores)
train_df = generate_student_data()
train_df = add_realistic_patterns(train_df)
train_df.to_csv('zetech_semester1_2025_complete.csv', index=False)
print(f"✅ Created: zetech_semester1_2025_complete.csv")
print(f"   - {len(train_df)} students")
print(f"   - Includes final exam scores")

# Prediction data (Semester 2 without final exam scores)
predict_df = generate_prediction_data()
predict_df = add_realistic_patterns(predict_df)
predict_df.to_csv('zetech_semester2_2025_to_predict.csv', index=False)
print(f"✅ Created: zetech_semester2_2025_to_predict.csv")
print(f"   - {len(predict_df)} students")
print(f"   - No final exam scores (to be predicted)")

print("\n" + "="*50)
print("📊 Data Statistics:")
print(f"Semester 1 - Average Final Exam: {train_df['final_exam_score'].mean():.1f}")
print(f"Semester 1 - Pass Rate (>40%): {(train_df['final_exam_score'] > 40).mean()*100:.1f}%")
print(f"Semester 1 - Average Attendance: {train_df['attendance_rate'].mean():.1f}%")
print(f"Semester 2 - Average Attendance: {predict_df['attendance_rate'].mean():.1f}%")
print("\n✅ Data generation complete! Run 'streamlit run view_data.py' to view the data")