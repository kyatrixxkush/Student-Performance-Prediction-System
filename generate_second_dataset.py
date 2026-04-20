# generate_second_dataset.py
import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(123)
random.seed(123)

N_STUDENTS = 150

# Different university structure - European style
first_names = ['Emma', 'Lucas', 'Sophie', 'Louis', 'Chloe', 'Hugo', 'Lea', 'Jules', 
               'Anna', 'Max', 'Mia', 'Felix', 'Lena', 'Paul', 'Sarah', 'Tom', 
               'Lisa', 'Ben', 'Nina', 'Alex', 'Julia', 'David', 'Laura', 'Chris']

last_names = ['Martin', 'Bernard', 'Dubois', 'Thomas', 'Robert', 'Richard', 'Petit', 'Durand',
              'Leroy', 'Moreau', 'Simon', 'Laurent', 'Michel', 'Garcia', 'David', 'Bertrand']

# ============================================
# Different University Structure:
# - 2 Midterms (out of 100 each, 40% total)
# - 4 Quizzes (out of 20 each, 20% total)
# - 1 Project (out of 50, 20% total)
# - Participation (out of 10, 5% total)
# - Attendance (out of 100, 5% total)
# - Final Exam (out of 100, 10% total) - TARGET
# ============================================

def generate_european_university_data():
    """Generate data for a European-style university"""
    
    # Base ability level
    ability = np.random.beta(2, 2, N_STUDENTS) * 100
    
    # Midterms (out of 100)
    midterm1 = np.clip(ability * 0.7 + np.random.normal(0, 12, N_STUDENTS), 0, 100)
    midterm2 = np.clip(ability * 0.75 + np.random.normal(0, 11, N_STUDENTS), 0, 100)
    
    # Quizzes (out of 20)
    quiz1 = np.clip(ability * 0.6 + np.random.normal(0, 10, N_STUDENTS), 0, 20)
    quiz2 = np.clip(ability * 0.65 + np.random.normal(0, 10, N_STUDENTS), 0, 20)
    quiz3 = np.clip(ability * 0.7 + np.random.normal(0, 9, N_STUDENTS), 0, 20)
    quiz4 = np.clip(ability * 0.75 + np.random.normal(0, 9, N_STUDENTS), 0, 20)
    
    # Project (out of 50)
    project = np.clip(ability * 0.8 + np.random.normal(0, 8, N_STUDENTS), 0, 50)
    
    # Participation (out of 10)
    participation = np.clip(ability * 0.5 + np.random.normal(0, 15, N_STUDENTS), 0, 10)
    
    # Attendance (percentage)
    attendance = np.clip(ability * 0.6 + np.random.normal(0, 15, N_STUDENTS), 40, 100)
    
    # Final exam (out of 100) - TARGET
    final_exam = np.clip(ability * 0.85 + np.random.normal(0, 10, N_STUDENTS), 0, 100)
    
    # Create student IDs and names
    student_ids = [f"EU/{random.choice(['CS','ENG','BUS','MED'])}/{str(i).zfill(3)}" for i in range(1, N_STUDENTS+1)]
    student_names = [f"{random.choice(first_names)} {random.choice(last_names)}" for _ in range(N_STUDENTS)]
    
    # Programs
    programs = []
    for _ in range(N_STUDENTS):
        if random.random() < 0.35:
            programs.append('Computer Science')
        elif random.random() < 0.6:
            programs.append('Engineering')
        elif random.random() < 0.8:
            programs.append('Business')
        else:
            programs.append('Medicine')
    
    # Create dataframe
    data = {
        'student_id': student_ids,
        'student_name': student_names,
        'program': programs,
        'semester': 'Fall 2025',
        'midterm_1': np.round(midterm1, 1),
        'midterm_2': np.round(midterm2, 1),
        'quiz_1': np.round(quiz1, 1),
        'quiz_2': np.round(quiz2, 1),
        'quiz_3': np.round(quiz3, 1),
        'quiz_4': np.round(quiz4, 1),
        'project_score': np.round(project, 1),
        'participation': np.round(participation, 1),
        'attendance_rate': np.round(attendance, 1),
        'final_exam': np.round(final_exam, 1)
    }
    
    return pd.DataFrame(data)

def generate_prediction_data():
    """Generate data for next semester (without final exam)"""
    
    ability = np.random.beta(2, 2, N_STUDENTS) * 100
    
    # Slight variations
    midterm1 = np.clip(ability * 0.72 + np.random.normal(0, 12, N_STUDENTS), 0, 100)
    midterm2 = np.clip(ability * 0.77 + np.random.normal(0, 11, N_STUDENTS), 0, 100)
    
    quiz1 = np.clip(ability * 0.62 + np.random.normal(0, 10, N_STUDENTS), 0, 20)
    quiz2 = np.clip(ability * 0.67 + np.random.normal(0, 10, N_STUDENTS), 0, 20)
    quiz3 = np.clip(ability * 0.72 + np.random.normal(0, 9, N_STUDENTS), 0, 20)
    quiz4 = np.clip(ability * 0.77 + np.random.normal(0, 9, N_STUDENTS), 0, 20)
    
    project = np.clip(ability * 0.82 + np.random.normal(0, 8, N_STUDENTS), 0, 50)
    participation = np.clip(ability * 0.52 + np.random.normal(0, 15, N_STUDENTS), 0, 10)
    attendance = np.clip(ability * 0.62 + np.random.normal(0, 15, N_STUDENTS), 40, 100)
    
    # No final exam in prediction data
    
    student_ids = [f"EU/{random.choice(['CS','ENG','BUS','MED'])}/{str(i).zfill(3)}" for i in range(1, N_STUDENTS+1)]
    student_names = [f"{random.choice(first_names)} {random.choice(last_names)}" for _ in range(N_STUDENTS)]
    
    programs = []
    for _ in range(N_STUDENTS):
        if random.random() < 0.35:
            programs.append('Computer Science')
        elif random.random() < 0.6:
            programs.append('Engineering')
        elif random.random() < 0.8:
            programs.append('Business')
        else:
            programs.append('Medicine')
    
    data = {
        'student_id': student_ids,
        'student_name': student_names,
        'program': programs,
        'semester': 'Spring 2026',
        'midterm_1': np.round(midterm1, 1),
        'midterm_2': np.round(midterm2, 1),
        'quiz_1': np.round(quiz1, 1),
        'quiz_2': np.round(quiz2, 1),
        'quiz_3': np.round(quiz3, 1),
        'quiz_4': np.round(quiz4, 1),
        'project_score': np.round(project, 1),
        'participation': np.round(participation, 1),
        'attendance_rate': np.round(attendance, 1)
    }
    
    return pd.DataFrame(data)

# Generate datasets
print("="*60)
print("Generating Second University Dataset (European Style)")
print("="*60)

# Training data (with final exam)
train_df = generate_european_university_data()
train_df.to_csv('european_university_training.csv', index=False)

# Prediction data (without final exam)
predict_df = generate_prediction_data()
predict_df.to_csv('european_university_to_predict.csv', index=False)

print(f"\n✅ Training Data: {len(train_df)} students")
print(f"   Columns: {list(train_df.columns)}")
print(f"   Structure: 2 Midterms, 4 Quizzes, 1 Project, Participation, Attendance")
print(f"   Final Exam weight: 10% of total grade")

print(f"\n✅ Prediction Data: {len(predict_df)} students")
print(f"   Columns: {list(predict_df.columns)}")
print(f"   (No final exam column - to be predicted)")

print("\n📊 Sample of training data:")
print(train_df.head(10).to_string())

print("\n📊 Sample of prediction data:")
print(predict_df.head(10).to_string())

# Show statistics
print("\n📈 Training Data Statistics:")
print(f"   Midterm 1: {train_df['midterm_1'].mean():.1f} ± {train_df['midterm_1'].std():.1f}")
print(f"   Midterm 2: {train_df['midterm_2'].mean():.1f} ± {train_df['midterm_2'].std():.1f}")
print(f"   Final Exam: {train_df['final_exam'].mean():.1f} ± {train_df['final_exam'].std():.1f}")
print(f"   Attendance: {train_df['attendance_rate'].mean():.1f}%")