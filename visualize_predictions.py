# visualize_predictions.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load predictions
predict_df = pd.read_csv('zetech_semester2_predictions.csv')
train_df = pd.read_csv('zetech_semester1_2025_complete.csv')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create visualizations
fig = plt.figure(figsize=(15, 10))

# 1. Prediction Distribution
plt.subplot(2, 3, 1)
plt.hist(predict_df['predicted_final_score'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
plt.axvline(x=40, color='red', linestyle='--', linewidth=2, label='Passing Threshold')
plt.axvline(x=predict_df['predicted_final_score'].mean(), color='green', linestyle='--', linewidth=2, label=f"Mean: {predict_df['predicted_final_score'].mean():.1f}")
plt.xlabel('Predicted Final Score')
plt.ylabel('Number of Students')
plt.title('Distribution of Predicted Scores')
plt.legend()

# 2. Risk Category Distribution
plt.subplot(2, 3, 2)
risk_counts = predict_df['risk_category'].value_counts()
colors = ['red', 'orange', 'green']
plt.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', colors=colors, startangle=90)
plt.title('Risk Category Distribution')

# 3. Predictions by Course
plt.subplot(2, 3, 3)
course_means = predict_df.groupby('course')['predicted_final_score'].mean().sort_values()
course_means.plot(kind='barh', color='coral')
plt.xlabel('Average Predicted Score')
plt.title('Average Prediction by Course')
plt.axvline(x=40, color='red', linestyle='--', linewidth=1)

# 4. Attendance vs Predicted Score
plt.subplot(2, 3, 4)
plt.scatter(predict_df['attendance_rate'], predict_df['predicted_final_score'], alpha=0.6, c='blue')
plt.axhline(y=40, color='red', linestyle='--', linewidth=1)
plt.xlabel('Attendance Rate (%)')
plt.ylabel('Predicted Final Score')
plt.title('Attendance vs Predicted Score')
z = np.polyfit(predict_df['attendance_rate'], predict_df['predicted_final_score'], 1)
p = np.poly1d(z)
plt.plot(predict_df['attendance_rate'].sort_values(), p(predict_df['attendance_rate'].sort_values()), "r--", alpha=0.8)

# 5. CAT1 vs Predicted Score
plt.subplot(2, 3, 5)
plt.scatter(predict_df['cat1_score'], predict_df['predicted_final_score'], alpha=0.6, c='green')
plt.axhline(y=40, color='red', linestyle='--', linewidth=1)
plt.axvline(x=40, color='orange', linestyle='--', linewidth=1)
plt.xlabel('CAT1 Score (%)')
plt.ylabel('Predicted Final Score')
plt.title('CAT1 vs Predicted Score')

# 6. Risk by Fees Status
plt.subplot(2, 3, 6)
risk_by_fees = pd.crosstab(predict_df['fees_status'], predict_df['risk_category'], normalize='index') * 100
risk_by_fees.plot(kind='bar', stacked=True, color=['red', 'orange', 'green'], ax=plt.gca())
plt.xlabel('Fees Status')
plt.ylabel('Percentage')
plt.title('Risk Distribution by Fees Status')
plt.legend(title='Risk Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()

plt.suptitle('Zetech University - Semester 2 Final Exam Predictions', fontsize=16, y=1.02)
plt.savefig('prediction_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Visualization saved as 'prediction_visualizations.png'")

# Additional detailed analysis
print("\n" + "="*60)
print("DETAILED PREDICTION ANALYSIS")
print("="*60)

# Top 10 students needing intervention
print("\n🔴 TOP 10 STUDENTS NEEDING IMMEDIATE INTERVENTION:")
top_risk = predict_df.nsmallest(10, 'predicted_final_score')[
    ['student_name', 'student_id', 'course', 'predicted_final_score', 
     'attendance_rate', 'cat1_score', 'fees_status']
]
print(top_risk.to_string(index=False))

# Top 10 high performers
print("\n🟢 TOP 10 PREDICTED HIGH PERFORMERS:")
top_performers = predict_df.nlargest(10, 'predicted_final_score')[
    ['student_name', 'student_id', 'course', 'predicted_final_score', 
     'attendance_rate', 'cat1_score']
]
print(top_performers.to_string(index=False))

# Course-level insights
print("\n📚 COURSE-LEVEL INSIGHTS:")
course_stats = predict_df.groupby('course').agg({
    'predicted_final_score': ['mean', 'std', 'min', 'max'],
    'student_id': 'count'
}).round(1)
course_stats.columns = ['Avg_Score', 'Std_Dev', 'Min_Score', 'Max_Score', 'Students']
course_stats['Pass_Rate'] = (predict_df.groupby('course')['predicted_final_score']
                              .apply(lambda x: (x >= 40).sum()) / 
                              predict_df.groupby('course')['student_id'].count() * 100).round(1)
print(course_stats.to_string())