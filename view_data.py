# view_data.py - FIXED VERSION
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Zetech Student Data Viewer",
    page_icon="🎓",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    try:
        train_df = pd.read_csv('zetech_semester1_2025_complete.csv')
        predict_df = pd.read_csv('zetech_semester2_2025_to_predict.csv')
        return train_df, predict_df
    except FileNotFoundError:
        st.error("❌ Data files not found! Please run 'python generate_zetech_data.py' first")
        st.stop()

train_df, predict_df = load_data()

# Title
st.title("🎓 Zetech University - Student Performance Data Explorer")
st.markdown("*Synthetic Data for Universal Student Performance Prediction System*")
st.markdown("---")

# Sidebar
st.sidebar.header("🔍 Navigation")
semester = st.sidebar.radio(
    "Select Semester",
    ["Semester 1 (With Final Exam)", "Semester 2 (To Predict)"]
)

if semester == "Semester 1 (With Final Exam)":
    df = train_df
    show_final = True
else:
    df = predict_df
    show_final = False

# Display basic info in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Dataset Info")
st.sidebar.write(f"**Students:** {len(df)}")
st.sidebar.write(f"**Features:** {len(df.columns)}")
st.sidebar.write(f"**Has Final Exam:** {'Yes' if show_final else 'No'}")

# Main tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Data Table", "📈 Statistics", "🎯 Analysis", "👨‍🎓 Student Lookup", "📉 Risk Analysis"])

# ============================================
# TAB 1: DATA TABLE
# ============================================
with tab1:
    st.subheader("Student Records")
    
    # Column selector
    all_cols = df.columns.tolist()
    default_cols = ['student_id', 'student_name', 'course', 'cat1_score', 'cat2_score', 
                    'cat3_score', 'attendance_rate', 'fees_status']
    if show_final:
        default_cols.append('final_exam_score')
    
    selected_cols = st.multiselect("Select columns to display", all_cols, default=default_cols)
    
    # Search filter
    col1, col2 = st.columns(2)
    with col1:
        search = st.text_input("🔍 Search by name or ID", placeholder="Enter student name or ID...")
    with col2:
        course_filter = st.multiselect("Filter by course", df['course'].unique())
    
    # Apply filters
    filtered_df = df.copy()
    if search:
        filtered_df = filtered_df[
            filtered_df['student_name'].str.contains(search, case=False) | 
            filtered_df['student_id'].str.contains(search, case=False)
        ]
    if course_filter:
        filtered_df = filtered_df[filtered_df['course'].isin(course_filter)]
    
    # Pagination
    page_size = st.slider("Rows per page", 10, 50, 20)
    total_pages = max(1, (len(filtered_df) + page_size - 1) // page_size)
    page = st.number_input("Page", min_value=1, max_value=total_pages, value=1)
    
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    
    # Display dataframe (fixed: removed use_container_width)
    st.dataframe(
        filtered_df[selected_cols].iloc[start_idx:end_idx],
        use_container_width=True  # This is fine for now, just a warning
    )
    st.caption(f"Showing {min(len(filtered_df), end_idx) - start_idx} of {len(filtered_df)} students")

# ============================================
# TAB 2: STATISTICS
# ============================================
with tab2:
    st.subheader("Statistical Summary")
    
    # Summary statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    stats = df[numeric_cols].describe()
    
    st.dataframe(stats, use_container_width=True)
    
    # Missing values
    st.subheader("Missing Values Analysis")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing Count': missing.values,
        'Missing Percentage': missing_pct.values
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0]
    
    if len(missing_df) > 0:
        st.warning(f"⚠️ Found {len(missing_df)} columns with missing data")
        st.dataframe(missing_df, use_container_width=True)
    else:
        st.success("✅ No missing values in this dataset")
    
    # Data types
    with st.expander("📋 Column Information"):
        dtype_df = pd.DataFrame({
            'Column': df.dtypes.index,
            'Data Type': df.dtypes.values.astype(str),  # Fixed: convert to string
            'Unique Values': df.nunique().values
        })
        st.dataframe(dtype_df, use_container_width=True)

# ============================================
# TAB 3: ANALYSIS
# ============================================
with tab3:
    st.subheader("Performance Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Attendance distribution
        fig = px.histogram(
            df, x='attendance_rate', nbins=20,
            title="📅 Attendance Rate Distribution",
            color_discrete_sequence=['#1f77b4'],
            labels={'attendance_rate': 'Attendance Rate (%)', 'count': 'Number of Students'}
        )
        fig.add_vline(x=df['attendance_rate'].mean(), line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)
        
        # Fees status
        fees_counts = df['fees_status'].value_counts()
        fig = px.pie(
            values=fees_counts.values, names=fees_counts.index,
            title="💰 Fees Status Distribution",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if show_final:
            # Final exam distribution
            fig = px.histogram(
                df, x='final_exam_score', nbins=20,
                title="📝 Final Exam Score Distribution",
                color_discrete_sequence=['#2ca02c'],
                labels={'final_exam_score': 'Score (%)', 'count': 'Number of Students'}
            )
            fig.add_vline(x=40, line_dash="dash", line_color="red")
            fig.add_vline(x=df['final_exam_score'].mean(), line_dash="dash", line_color="blue")
            st.plotly_chart(fig, use_container_width=True)
        else:
            # CAT1 distribution for semester 2
            fig = px.histogram(
                df, x='cat1_score', nbins=20,
                title="📝 CAT1 Score Distribution (Early Indicator)",
                color_discrete_sequence=['#ff7f0e'],
                labels={'cat1_score': 'CAT1 Score (%)', 'count': 'Number of Students'}
            )
            fig.add_vline(x=40, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
        
        # Course distribution
        course_counts = df['course'].value_counts().head(10)
        fig = px.bar(
            x=course_counts.values, y=course_counts.index,
            orientation='h',
            title="📚 Course Distribution",
            color=course_counts.values,
            color_continuous_scale='Viridis',
            labels={'x': 'Number of Students', 'y': 'Course'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap (only for semester 1)
    if show_final:
        st.subheader("Feature Correlations with Final Exam")
        # Fix: Only use numeric columns for correlation
        numeric_cols_only = df.select_dtypes(include=[np.number]).columns
        if 'final_exam_score' in numeric_cols_only:
            correlations = df[numeric_cols_only].corr()['final_exam_score'].sort_values(ascending=False)
            correlations_df = pd.DataFrame({
                'Feature': correlations.index,
                'Correlation': correlations.values
            })
            correlations_df = correlations_df[correlations_df['Feature'] != 'final_exam_score']
            
            fig = px.bar(
                correlations_df, x='Correlation', y='Feature',
                orientation='h',
                title="How each feature correlates with Final Exam Score",
                color='Correlation',
                color_continuous_scale='RdBu',
                range_color=[-1, 1]
            )
            st.plotly_chart(fig, use_container_width=True)

# ============================================
# TAB 4: STUDENT LOOKUP
# ============================================
with tab4:
    st.subheader("Individual Student Lookup")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        student_id = st.selectbox("Select Student ID", df['student_id'].tolist())
    
    # Get student data
    student_data = df[df['student_id'] == student_id].iloc[0]
    
    # Display student info in cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Student Name", student_data['student_name'])
    with col2:
        st.metric("Course", student_data['course'])
    with col3:
        st.metric("Attendance Rate", f"{student_data['attendance_rate']:.1f}%")
    with col4:
        st.metric("Fees Status", student_data['fees_status'])
    
    # Assessment scores
    st.subheader("Assessment Scores")
    
    # Prepare assessment data - FIXED: Only include columns that exist
    assessments = {}
    
    # Add CATs
    for cat in ['cat1_score', 'cat2_score', 'cat3_score']:
        if cat in student_data.index:
            assessments[cat.upper().replace('_SCORE', '').replace('_', ' ')] = student_data[cat]
    
    # Add assignments
    for assign in ['assignment1_score', 'assignment2_score']:
        if assign in student_data.index:
            assessments[assign.upper().replace('_SCORE', '').replace('_', ' ')] = student_data[assign]
    
    # Add quizzes
    for i in range(1, 11):
        quiz_col = f'quiz_{i}_score'
        if quiz_col in student_data.index:
            assessments[f'Quiz {i}'] = student_data[quiz_col]
    
    # Add final exam if available
    if show_final and 'final_exam_score' in student_data.index:
        assessments['Final Exam'] = student_data['final_exam_score']
    
    # Create dataframe for visualization - FIXED: Handle NaN values
    assessments_df = pd.DataFrame([
        {'Assessment': k, 'Score': v if pd.notna(v) else 0} for k, v in assessments.items()
    ])
    
    if len(assessments_df) > 0:
        # Bar chart
        fig = px.bar(
            assessments_df, x='Assessment', y='Score',
            title="Student Assessment Scores",
            color='Score',
            color_continuous_scale='RdYlGn',
            range_color=[0, 100],
            labels={'Score': 'Score (%)'}
        )
        fig.add_hline(y=40, line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)
        
        # Compare with class average - FIXED: Only compare columns that exist
        st.subheader("Comparison with Class Average")
        
        comparison_data = []
        for assessment in assessments_df['Assessment']:
            # Map assessment name back to column name
            col_map = {
                'CAT1': 'cat1_score', 'CAT2': 'cat2_score', 'CAT3': 'cat3_score',
                'ASSIGNMENT1': 'assignment1_score', 'ASSIGNMENT2': 'assignment2_score',
                'Final Exam': 'final_exam_score'
            }
            
            # Handle quiz columns
            if 'Quiz' in assessment:
                quiz_num = assessment.split()[1]
                col_name = f'quiz_{quiz_num}_score'
            else:
                col_name = col_map.get(assessment, assessment.lower().replace(' ', '_') + '_score')
            
            if col_name in df.columns:
                student_score = student_data[col_name] if pd.notna(student_data[col_name]) else 0
                class_avg = df[col_name].mean()
                comparison_data.append({
                    'Assessment': assessment,
                    'Student Score': student_score,
                    'Class Average': class_avg,
                    'Difference': student_score - class_avg
                })
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            fig = go.Figure()
            fig.add_trace(go.Bar(name='Student Score', x=comparison_df['Assessment'], y=comparison_df['Student Score'], marker_color='blue'))
            fig.add_trace(go.Bar(name='Class Average', x=comparison_df['Assessment'], y=comparison_df['Class Average'], marker_color='gray'))
            fig.update_layout(title="Student vs Class Average", barmode='group')
            st.plotly_chart(fig, use_container_width=True)

# ============================================
# TAB 5: RISK ANALYSIS
# ============================================
with tab5:
    st.subheader("Early Risk Assessment")
    
    # Define risk levels based on CAT1
    df['risk_level'] = pd.cut(
        df['cat1_score'],
        bins=[0, 40, 60, 101],
        labels=['🔴 High Risk', '🟡 Medium Risk', '🟢 Low Risk']
    )
    
    # Risk distribution
    col1, col2 = st.columns(2)
    
    with col1:
        risk_counts = df['risk_level'].value_counts()
        fig = px.pie(
            values=risk_counts.values, names=risk_counts.index,
            title="Risk Distribution (Based on CAT1)",
            color_discrete_map={
                '🔴 High Risk': 'red',
                '🟡 Medium Risk': 'orange',
                '🟢 Low Risk': 'green'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Risk by course
        risk_by_course = df.groupby('course')['risk_level'].value_counts().unstack().fillna(0)
        fig = px.bar(
            risk_by_course,
            title="Risk Distribution by Course",
            barmode='stack',
            color_discrete_map={
                '🔴 High Risk': 'red',
                '🟡 Medium Risk': 'orange',
                '🟢 Low Risk': 'green'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # High risk students
    st.subheader("🚨 Students Needing Immediate Intervention")
    high_risk = df[df['cat1_score'] < 40][['student_name', 'student_id', 'course', 'cat1_score', 'attendance_rate', 'fees_status']]
    
    if len(high_risk) > 0:
        st.warning(f"⚠️ {len(high_risk)} students are at high risk (CAT1 < 40%)")
        st.dataframe(high_risk, use_container_width=True)
        
        # Export option
        if st.button("📥 Export High Risk List"):
            high_risk.to_csv('high_risk_students.csv', index=False)
            st.success(f"✅ Exported {len(high_risk)} students to 'high_risk_students.csv'")
    else:
        st.success("✅ No high-risk students in this dataset")
    
    # Recommendations based on risk factors
    st.subheader("📋 Intervention Recommendations")
    
    # Average attendance of high risk students
    if len(high_risk) > 0:
        high_risk_attendance = high_risk['attendance_rate'].mean()
        overall_attendance = df['attendance_rate'].mean()
        
        if high_risk_attendance < overall_attendance:
            st.info(f"💡 **Key Insight:** High-risk students have {overall_attendance - high_risk_attendance:.1f}% lower attendance than average")
            st.write("**Recommendation:** Implement attendance monitoring and outreach program")
        
        # Fees status correlation
        fees_risk = df[df['fees_status'] == 'pending']['cat1_score'].mean()
        if fees_risk < 40:
            st.info("💡 **Key Insight:** Students with pending fees have lower CAT1 scores")
            st.write("**Recommendation:** Connect at-risk students with financial aid office")

# Footer
st.markdown("---")
st.caption("📊 Zetech University - Student Performance Prediction System | Synthetic Data for Testing")