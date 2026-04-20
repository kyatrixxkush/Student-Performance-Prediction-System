# prediction_dashboard.py - FINAL FIXED VERSION
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Zetech Student Performance Predictions",
    page_icon="🎓",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    try:
        # Load prediction results
        predictions_df = pd.read_csv('zetech_semester2_predictions.csv')
        
        # Load original data for comparison
        train_df = pd.read_csv('zetech_semester1_2025_complete.csv')
        predict_original = pd.read_csv('zetech_semester2_2025_to_predict.csv')
        
        # Fill any NaN values for visualization (using proper pandas 2.0+ syntax)
        numeric_cols = predictions_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            predictions_df[col] = predictions_df[col].fillna(predictions_df[col].median())
        
        # Fill categorical NaNs
        predictions_df['risk_category'] = predictions_df['risk_category'].fillna('Medium Risk')
        predictions_df['fees_status'] = predictions_df['fees_status'].fillna('pending')
        predictions_df['course'] = predictions_df['course'].fillna('Unknown')
        
        return predictions_df, train_df, predict_original
    except FileNotFoundError as e:
        st.error(f"❌ Data files not found! Please run 'python prediction_model.py' first\n\nError: {e}")
        st.stop()

predictions_df, train_df, predict_original = load_data()

# Title
st.title("🎓 Zetech University - Student Performance Prediction Dashboard")
st.markdown("*AI-Powered Final Exam Predictions for Semester 2, 2025*")
st.markdown("---")

# Sidebar
st.sidebar.header("🔍 Dashboard Controls")

st.sidebar.markdown(f"""
### 📊 System Information
- **University:** Zetech University  
- **Semester:** Semester 2, 2025  
- **Total Students:** {len(predictions_df)}  
- **Model:** Random Forest  
- **Status:** Active
""")

# Filters
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Filters")

# Course filter
courses = ['All'] + sorted(predictions_df['course'].unique().tolist())
selected_course = st.sidebar.selectbox("Select Course", courses)

# Risk filter
risk_filter = st.sidebar.multiselect(
    "Risk Category",
    options=['High Risk', 'Medium Risk', 'Low Risk'],
    default=['High Risk', 'Medium Risk', 'Low Risk']
)

# Score range filter
min_score = st.sidebar.slider(
    "Minimum Predicted Score",
    min_value=0,
    max_value=100,
    value=0
)

# Search student
st.sidebar.markdown("---")
search_student = st.sidebar.text_input("🔍 Search Student by Name or ID")

# Apply filters
filtered_df = predictions_df.copy()
if selected_course != 'All':
    filtered_df = filtered_df[filtered_df['course'] == selected_course]
filtered_df = filtered_df[filtered_df['risk_category'].isin(risk_filter)]
filtered_df = filtered_df[filtered_df['predicted_final_score'] >= min_score]
if search_student:
    filtered_df = filtered_df[
        filtered_df['student_name'].str.contains(search_student, case=False) |
        filtered_df['student_id'].str.contains(search_student, case=False)
    ]

# ============================================
# MAIN DASHBOARD
# ============================================

# Key Metrics Row
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "Total Students",
        len(filtered_df),
        delta=f"of {len(predictions_df)} total"
    )

with col2:
    high_risk = len(filtered_df[filtered_df['risk_category'] == 'High Risk'])
    st.metric(
        "⚠️ High Risk",
        high_risk,
        delta=f"{(high_risk/len(filtered_df)*100 if len(filtered_df) > 0 else 0):.1f}%",
        delta_color="inverse"
    )

with col3:
    medium_risk = len(filtered_df[filtered_df['risk_category'] == 'Medium Risk'])
    st.metric(
        "🟡 Medium Risk",
        medium_risk,
        delta=f"{(medium_risk/len(filtered_df)*100 if len(filtered_df) > 0 else 0):.1f}%"
    )

with col4:
    low_risk = len(filtered_df[filtered_df['risk_category'] == 'Low Risk'])
    st.metric(
        "🟢 Low Risk",
        low_risk,
        delta=f"{(low_risk/len(filtered_df)*100 if len(filtered_df) > 0 else 0):.1f}%"
    )

with col5:
    avg_score = filtered_df['predicted_final_score'].mean()
    last_sem_avg = train_df['final_exam_score'].mean() if 'final_exam_score' in train_df.columns else 55.0
    st.metric(
        "📊 Avg Predicted Score",
        f"{avg_score:.1f}",
        delta=f"vs {last_sem_avg:.1f} last sem"
    )

st.markdown("---")

# ============================================
# MAIN CONTENT TABS
# ============================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Predictions Overview",
    "👨‍🎓 Student List",
    "📈 Analytics & Insights",
    "⚠️ Intervention Priority",
    "📋 Individual Student Report"
])

# ============================================
# TAB 1: PREDICTIONS OVERVIEW
# ============================================
with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        # Risk Distribution Pie Chart
        st.subheader("Risk Distribution")
        risk_counts = filtered_df['risk_category'].value_counts()
        fig = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            title="Student Risk Categories",
            color_discrete_map={
                'High Risk': 'red',
                'Medium Risk': 'orange',
                'Low Risk': 'green'
            },
            hole=0.3
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
        
        # Score Distribution by Course
        st.subheader("Score Distribution by Course")
        fig = px.box(
            filtered_df,
            x='course',
            y='predicted_final_score',
            color='risk_category',
            title="Predicted Scores by Course",
            color_discrete_map={
                'High Risk': 'red',
                'Medium Risk': 'orange',
                'Low Risk': 'green'
            }
        )
        fig.add_hline(y=40, line_dash="dash", line_color="red", annotation_text="Passing Threshold")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Predicted Score Distribution
        st.subheader("Predicted Score Distribution")
        fig = px.histogram(
            filtered_df,
            x='predicted_final_score',
            nbins=20,
            color='risk_category',
            title="Distribution of Predicted Final Scores",
            color_discrete_map={
                'High Risk': 'red',
                'Medium Risk': 'orange',
                'Low Risk': 'green'
            },
            labels={'predicted_final_score': 'Predicted Score (%)', 'count': 'Number of Students'}
        )
        fig.add_vline(x=40, line_dash="dash", line_color="red", annotation_text="Passing Threshold")
        fig.add_vline(x=60, line_dash="dash", line_color="orange", annotation_text="Good")
        fig.add_vline(x=70, line_dash="dash", line_color="green", annotation_text="Excellent")
        st.plotly_chart(fig, use_container_width=True)
        
        # Attendance vs Predicted Score
        st.subheader("Attendance Impact on Performance")
        fig = px.scatter(
            filtered_df,
            x='attendance_rate',
            y='predicted_final_score',
            color='risk_category',
            hover_data=['student_name', 'course', 'cat1_score'],
            title="Attendance Rate vs Predicted Score",
            color_discrete_map={
                'High Risk': 'red',
                'Medium Risk': 'orange',
                'Low Risk': 'green'
            },
            labels={'attendance_rate': 'Attendance Rate (%)', 'predicted_final_score': 'Predicted Score (%)'}
        )
        fig.add_hline(y=40, line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)

# ============================================
# TAB 2: STUDENT LIST
# ============================================
with tab2:
    st.subheader("Student Predictions List")
    
    # Display options
    col1, col2 = st.columns(2)
    with col1:
        rows_per_page = st.selectbox("Rows per page", [10, 25, 50, 100], index=0)
    with col2:
        sort_by = st.selectbox("Sort by", ['predicted_final_score', 'student_name', 'course', 'attendance_rate'])
    
    # Prepare display dataframe
    display_cols = ['student_id', 'student_name', 'course', 'predicted_final_score', 
                    'risk_category', 'attendance_rate', 'cat1_score', 'cat2_score', 
                    'cat3_score', 'fees_status', 'recommendation']
    
    # Ensure all columns exist
    available_cols = [col for col in display_cols if col in filtered_df.columns]
    display_df = filtered_df[available_cols].copy()
    display_df = display_df.sort_values(by=sort_by, ascending=False if sort_by == 'predicted_final_score' else True)
    
    # Pagination
    total_pages = max(1, (len(display_df) + rows_per_page - 1) // rows_per_page)
    page = st.number_input("Page", min_value=1, max_value=total_pages, value=1)
    
    start_idx = (page - 1) * rows_per_page
    end_idx = start_idx + rows_per_page
    
    # Simple display without styling to avoid compatibility issues
    st.dataframe(
        display_df.iloc[start_idx:end_idx],
        use_container_width=True,
        height=500
    )
    
    # Export option
    if st.button("📥 Export to CSV"):
        display_df.to_csv('student_predictions_export.csv', index=False)
        st.success("✅ Exported to 'student_predictions_export.csv'")

# ============================================
# TAB 3: ANALYTICS & INSIGHTS
# ============================================
with tab3:
    st.subheader("Deep Analytics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Correlation heatmap
        st.subheader("Feature Correlations")
        numeric_cols = ['predicted_final_score', 'attendance_rate', 'cat1_score', 
                       'cat2_score', 'cat3_score', 'assignment1_score', 'assignment2_score']
        # Only use columns that exist
        available_numeric = [col for col in numeric_cols if col in filtered_df.columns]
        if len(available_numeric) > 1:
            corr_matrix = filtered_df[available_numeric].corr()
            fig = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                title="Correlation Matrix",
                color_continuous_scale='RdBu',
                zmin=-1, zmax=1
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Fees Status Impact
        st.subheader("Impact of Fees Status")
        if 'fees_status' in filtered_df.columns:
            fees_impact = filtered_df.groupby('fees_status').agg({
                'predicted_final_score': ['mean', 'count'],
                'risk_category': lambda x: (x == 'High Risk').sum()
            }).round(1)
            fees_impact.columns = ['Avg Score', 'Students', 'High Risk Count']
            st.dataframe(fees_impact, use_container_width=True)
    
    with col2:
        # Risk by Course
        st.subheader("Risk Distribution by Course")
        if 'course' in filtered_df.columns and 'risk_category' in filtered_df.columns:
            risk_by_course = pd.crosstab(
                filtered_df['course'], 
                filtered_df['risk_category'],
                normalize='index'
            ) * 100
            fig = px.bar(
                risk_by_course,
                title="Risk Percentage by Course",
                barmode='stack',
                color_discrete_map={
                    'High Risk': 'red',
                    'Medium Risk': 'orange',
                    'Low Risk': 'green'
                },
                labels={'value': 'Percentage (%)', 'course': 'Course'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Top 10 At-Risk Features
        st.subheader("Common Characteristics of High Risk Students")
        high_risk_students = filtered_df[filtered_df['risk_category'] == 'High Risk']
        if len(high_risk_students) > 0:
            avg_attendance = high_risk_students['attendance_rate'].mean()
            avg_cat1 = high_risk_students['cat1_score'].mean()
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Average Attendance", f"{avg_attendance:.1f}%")
            with col_b:
                st.metric("Average CAT1 Score", f"{avg_cat1:.1f}%")
            st.warning(f"💡 **Insight:** {len(high_risk_students)} students need immediate intervention")
        else:
            st.success("✅ No high-risk students in current filter")

# ============================================
# TAB 4: INTERVENTION PRIORITY
# ============================================
with tab4:
    st.subheader("🚨 Students Needing Immediate Intervention")
    
    # Priority sorting
    priority_df = filtered_df[filtered_df['risk_category'] == 'High Risk'].copy()
    priority_df = priority_df.sort_values('predicted_final_score', ascending=True)
    
    if len(priority_df) > 0:
        st.warning(f"⚠️ {len(priority_df)} students require immediate attention!")
        
        # Display priority list with recommendations
        for idx, (_, student) in enumerate(priority_df.iterrows()):
            with st.expander(f"🔴 {student['student_name']} - {student['student_id']} - Predicted Score: {student['predicted_final_score']:.1f}%"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Course", student['course'])
                    st.metric("Attendance", f"{student['attendance_rate']:.1f}%")
                
                with col2:
                    st.metric("CAT1 Score", f"{student['cat1_score']:.1f}")
                    st.metric("CAT2 Score", f"{student['cat2_score']:.1f}")
                
                with col3:
                    st.metric("CAT3 Score", f"{student['cat3_score']:.1f}")
                    st.metric("Fees Status", student['fees_status'])
                
                st.info(f"📋 **Recommendation:** {student['recommendation']}")
    else:
        st.success("✅ No high-risk students in the current selection!")

# ============================================
# TAB 5: INDIVIDUAL STUDENT REPORT
# ============================================
with tab5:
    st.subheader("Individual Student Performance Report")
    
    # Student selector
    if len(filtered_df) > 0:
        student_list = filtered_df['student_name'].tolist()
        selected_student = st.selectbox("Select Student", student_list)
        
        if selected_student:
            student_data = filtered_df[filtered_df['student_name'] == selected_student].iloc[0]
            
            # Student profile
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Student ID", student_data['student_id'])
            with col2:
                st.metric("Course", student_data['course'])
            with col3:
                st.metric("Predicted Score", f"{student_data['predicted_final_score']:.1f}%")
            with col4:
                st.metric("Risk Level", student_data['risk_category'])
            
            # Assessment comparison
            st.subheader("Assessment Performance")
            
            # Prepare data for comparison
            assessments = ['cat1_score', 'cat2_score', 'cat3_score', 'assignment1_score', 'assignment2_score']
            existing_assessments = [ass for ass in assessments if ass in filtered_df.columns]
            
            if existing_assessments:
                student_scores = [student_data[ass] if pd.notna(student_data[ass]) else 0 for ass in existing_assessments]
                class_averages = [filtered_df[ass].mean() for ass in existing_assessments]
                
                fig = go.Figure(data=[
                    go.Bar(name='Student Score', x=existing_assessments, y=student_scores, marker_color='blue'),
                    go.Bar(name='Class Average', x=existing_assessments, y=class_averages, marker_color='lightgray')
                ])
                fig.update_layout(
                    title="Student Performance vs Class Average",
                    barmode='group',
                    yaxis_title="Score (%)",
                    xaxis_title="Assessment"
                )
                fig.add_hline(y=40, line_dash="dash", line_color="red")
                st.plotly_chart(fig, use_container_width=True)
            
            # Recommendations
            st.subheader("Personalized Recommendations")
            st.info(f"📋 {student_data['recommendation']}")
            
            # Study plan
            with st.expander("📚 Recommended Study Plan"):
                st.markdown("""
                **Weekly Study Schedule:**
                - **Monday:** Review CAT1 and CAT2 weak areas
                - **Wednesday:** Practice assignments and quizzes
                - **Friday:** Group study session
                - **Saturday:** Take practice tests
                
                **Resources:**
                - Online tutorials and past papers
                - Peer tutoring program available
                - Office hours: Mon-Thu 2-4 PM
                """)
    else:
        st.warning("No students match the selected filters")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
    🎓 Zetech University - AI-Powered Student Success System<br>
    Predictions based on historical data and machine learning models
    </div>
    """,
    unsafe_allow_html=True
)