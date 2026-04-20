# generate_third_dataset.py - COMPLETELY FIXED
import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(456)
random.seed(456)

N_STUDENTS = 180

# Asian names
first_names = ['Wei', 'Min', 'Jun', 'Jing', 'Hao', 'Li', 'Na', 'Chen', 'Yang', 'Ting', 
               'Ming', 'Fang', 'Dong', 'Mei', 'Feng', 'Lin', 'Hui', 'Qiang', 'Xiu', 'Yong']
last_names = ['Wang', 'Li', 'Zhang', 'Liu', 'Chen', 'Yang', 'Huang', 'Zhao', 'Zhou', 'Wu',
              'Xu', 'Sun', 'Ma', 'Zhu', 'Lin', 'Guo', 'He', 'Gao', 'Tang', 'Liang']

def generate_asian_university_data():
    """Generate data for Asian-style university with weekly assignments"""
    
    # Base ability level
    ability = np.random.beta(2, 2, N_STUDENTS) * 100
    
    # Weekly assignments (12 weeks) - out of 10
    # Create a list of weekly scores first
    weekly_scores = []
    for week in range(1, 13):
        difficulty = 0.7 + (week * 0.01)
        scores = np.clip(ability * difficulty + np.random.normal(0, 12, N_STUDENTS), 0, 10)
        weekly_scores.append(np.round(scores, 1))
    
    # Group projects (2 projects) - out of 100
    project1 = np.clip(ability * 0.75 + np.random.normal(0, 10, N_STUDENTS), 0, 100)
    project2 = np.clip(ability * 0.80 + np.random.normal(0, 9, N_STUDENTS), 0, 100)
    
    # Mid-term presentation - out of 50
    presentation = np.clip(ability * 0.70 + np.random.normal(0, 12, N_STUDENTS), 0, 50)
    
    # Class participation - out of 20
    participation = np.clip(ability * 0.50 + np.random.normal(0, 15, N_STUDENTS), 0, 20)
    
    # Attendance rate (%)
    attendance = np.clip(ability * 0.60 + np.random.normal(0, 15, N_STUDENTS), 40, 100)
    
    # Final exam (TARGET) - out of 100
    final_exam = np.clip(ability * 0.85 + np.random.normal(0, 10, N_STUDENTS), 0, 100)
    
    # Student IDs and names
    student_ids = [f"ASIA/{random.choice(['CS','IT','SE','DS'])}/{str(i).zfill(3)}" for i in range(1, N_STUDENTS+1)]
    student_names = [f"{random.choice(first_names)} {random.choice(last_names)}" for _ in range(N_STUDENTS)]
    
    # Majors
    majors = []
    for _ in range(N_STUDENTS):
        if random.random() < 0.3:
            majors.append('Computer Science')
        elif random.random() < 0.55:
            majors.append('Information Technology')
        elif random.random() < 0.75:
            majors.append('Software Engineering')
        else:
            majors.append('Data Science')
    
    # Create dataframe - build all data first
    data = {
        'student_id': student_ids,
        'student_name': student_names,
        'major': majors,
        'semester': 'Fall 2025',
        'attendance_rate': np.round(attendance, 1),
        'participation_score': np.round(participation, 1),
        'presentation_score': np.round(presentation, 1),
        'group_project_1': np.round(project1, 1),
        'group_project_2': np.round(project2, 1),
        'final_exam': np.round(final_exam, 1)
    }
    
    # Add weekly assignments one by one with correct column names
    for week_num in range(1, 13):
        data[f'week_{week_num}'] = weekly_scores[week_num - 1]
    
    df = pd.DataFrame(data)
    return df

def generate_prediction_data():
    """Generate data for next semester (without final exam)"""
    
    ability = np.random.beta(2, 2, N_STUDENTS) * 100
    
    # Weekly assignments
    weekly_scores = []
    for week in range(1, 13):
        difficulty = 0.72 + (week * 0.01)
        scores = np.clip(ability * difficulty + np.random.normal(0, 12, N_STUDENTS), 0, 10)
        weekly_scores.append(np.round(scores, 1))
    
    project1 = np.clip(ability * 0.77 + np.random.normal(0, 10, N_STUDENTS), 0, 100)
    project2 = np.clip(ability * 0.82 + np.random.normal(0, 9, N_STUDENTS), 0, 100)
    presentation = np.clip(ability * 0.72 + np.random.normal(0, 12, N_STUDENTS), 0, 50)
    participation = np.clip(ability * 0.52 + np.random.normal(0, 15, N_STUDENTS), 0, 20)
    attendance = np.clip(ability * 0.62 + np.random.normal(0, 15, N_STUDENTS), 40, 100)
    
    # No final exam in prediction data
    
    student_ids = [f"ASIA/{random.choice(['CS','IT','SE','DS'])}/{str(i).zfill(3)}" for i in range(1, N_STUDENTS+1)]
    student_names = [f"{random.choice(first_names)} {random.choice(last_names)}" for _ in range(N_STUDENTS)]
    
    majors = []
    for _ in range(N_STUDENTS):
        if random.random() < 0.3:
            majors.append('Computer Science')
        elif random.random() < 0.55:
            majors.append('Information Technology')
        elif random.random() < 0.75:
            majors.append('Software Engineering')
        else:
            majors.append('Data Science')
    
    data = {
        'student_id': student_ids,
        'student_name': student_names,
        'major': majors,
        'semester': 'Spring 2026',
        'attendance_rate': np.round(attendance, 1),
        'participation_score': np.round(participation, 1),
        'presentation_score': np.round(presentation, 1),
        'group_project_1': np.round(project1, 1),
        'group_project_2': np.round(project2, 1)
    }
    
    for week_num in range(1, 13):
        data[f'week_{week_num}'] = weekly_scores[week_num - 1]
    
    df = pd.DataFrame(data)
    return df

# Generate datasets
print("="*60)
print("Generating Third University Dataset (Asian Style - Weekly Assignments)")
print("="*60)

# Training data (with final exam)
train_df = generate_asian_university_data()
train_df.to_csv('asian_university_training.csv', index=False)
print(f"✅ Saved: asian_university_training.csv")

# Prediction data (without final exam)
predict_df = generate_prediction_data()
predict_df.to_csv('asian_university_to_predict.csv', index=False)
print(f"✅ Saved: asian_university_to_predict.csv")

print(f"\n📊 Training Data: {len(train_df)} students, {len(train_df.columns)} columns")
print(f"📊 Prediction Data: {len(predict_df)} students, {len(predict_df.columns)} columns")

print("\n📋 Training Data Columns:")
for i, col in enumerate(train_df.columns):
    print(f"  {i+1:2}. {col}")

print("\n📊 Sample of training data (first 5 rows, selected columns):")
display_cols = ['student_id', 'student_name', 'major', 'week_1', 'week_6', 'week_12', 'group_project_1', 'final_exam']
print(train_df[display_cols].head(5).to_string())

print("\n📈 Training Data Statistics:")
print(f"   Week 1 average: {train_df['week_1'].mean():.1f} ± {train_df['week_1'].std():.1f}")
print(f"   Week 6 average: {train_df['week_6'].mean():.1f} ± {train_df['week_6'].std():.1f}")
print(f"   Week 12 average: {train_df['week_12'].mean():.1f} ± {train_df['week_12'].std():.1f}")
print(f"   Group Project 1: {train_df['group_project_1'].mean():.1f} ± {train_df['group_project_1'].std():.1f}")
print(f"   Group Project 2: {train_df['group_project_2'].mean():.1f} ± {train_df['group_project_2'].std():.1f}")
print(f"   Presentation: {train_df['presentation_score'].mean():.1f} ± {train_df['presentation_score'].std():.1f}")
print(f"   Participation: {train_df['participation_score'].mean():.1f} ± {train_df['participation_score'].std():.1f}")
print(f"   Attendance: {train_df['attendance_rate'].mean():.1f}%")
print(f"   Final Exam: {train_df['final_exam'].mean():.1f} ± {train_df['final_exam'].std():.1f}")

print("\n✅ Dataset generation complete!")
print("\n🎯 Suggested Weights for Asian University:")
print("   - Each weekly assignment (12): 0.025 each (30% total)")
print("   - Each group project (2): 0.15 each (30% total)")
print("   - Presentation: 0.20 (20% total)")
print("   - Participation: 0.05 (5% total)")
print("   - Attendance: 0.05 (5% total)")
print("   - Total Assessments: 0.90 (90%)")
print("   - Final Exam: 0.10 (10%)")