import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="HR Attrition Predictor", page_icon="👔", layout="wide")

st.title("👔 HR Attrition Predictor")
st.markdown("Enter employee details to assess retention risk.")

# Load the trained model pipeline/pkl file locally
@st.cache_resource
def load_model():
    return joblib.load("attrition_pipeline.joblib")

model_and_features = load_model()
model = model_and_features["pipeline"]
features = model_and_features["feature_names"]

with st.form("attrition_form"):
    st.subheader("Employee Profile & Job Details")
    
    # Using columns to organize the 32 input features cleanly
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("**Personal Demographics**")
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        education = st.selectbox("Education Level (1-5)", [1, 2, 3, 4, 5], index=2)
        education_field = st.selectbox("Education Field", ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"])
        distance_from_home = st.number_input("Distance From Home (km)", min_value=1, value=10)
        num_companies_worked = st.number_input("Num Companies Worked", min_value=0, value=1)
        over18 = st.selectbox("Over 18", ["Y"])
        
    with col2:
        st.markdown("**Role & Department**")
        department = st.selectbox("Department", ["Research & Development", "Sales", "Human Resources"])
        job_role = st.selectbox("Job Role", ["Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Sales Executive", "Sales Representative", "Research Director", "Human Resources"])
        job_level = st.selectbox("Job Level (1-5)", [1, 2, 3, 4, 5], index=1)
        job_involvement = st.selectbox("Job Involvement (1-4)", [1, 2, 3, 4], index=2)
        business_travel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
        employee_number = st.number_input("Employee Number", min_value=1, value=1)
        over_time = st.selectbox("OverTime", ["Yes", "No"])
        stock_option_level = st.selectbox("Stock Option Level (0-3)", [0, 1, 2, 3], index=1)
        
    with col3:
        st.markdown("**Compensation & Ratings**")
        monthly_income = st.number_input("Monthly Income ($)", min_value=0, value=5000)
        daily_rate = st.number_input("Daily Rate", min_value=0, value=800)
        hourly_rate = st.number_input("Hourly Rate", min_value=0, value=70)
        monthly_rate = st.number_input("Monthly Rate", min_value=0, value=15000)
        percent_salary_hike = st.number_input("Percent Salary Hike (%)", min_value=0, value=15)
        performance_rating = st.selectbox("Performance Rating (1-4)", [1, 2, 3, 4], index=2)
        training_times_last_year = st.number_input("Training Times Last Year", min_value=0, value=2)
        
    with col4:
        st.markdown("**Satisfaction & Tenure**")
        environment_satisfaction = st.selectbox("Environment Satisfaction (1-4)", [1, 2, 3, 4], index=2)
        job_satisfaction = st.selectbox("Job Satisfaction (1-4)", [1, 2, 3, 4], index=2)
        relationship_satisfaction = st.selectbox("Relationship Satisfaction (1-4)", [1, 2, 3, 4], index=2)
        work_life_balance = st.selectbox("Work Life Balance (1-4)", [1, 2, 3, 4], index=2)
        total_working_years = st.number_input("Total Working Years", min_value=0, value=8)
        years_at_company = st.number_input("Years At Company", min_value=0, value=5)
        years_in_current_role = st.number_input("Years In Current Role", min_value=0, value=3)
        years_since_last_promotion = st.number_input("Years Since Last Promotion", min_value=0, value=1)
        years_with_curr_manager = st.number_input("Years With Curr Manager", min_value=0, value=3)
        
    st.markdown("---")
    submit = st.form_submit_button("Predict Attrition Risk", use_container_width=True)

if submit:
    # Payload is now dynamically populated entirely from Streamlit UI inputs
    payload = {
        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": daily_rate,
        "Department": department,
        "DistanceFromHome": distance_from_home,
        "Education": education,
        "EducationField": education_field,
        "EmployeeNumber": employee_number,
        "EnvironmentSatisfaction": environment_satisfaction,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": num_companies_worked,
        "Over18": over18,
        "OverTime": over_time,
        "PercentSalaryHike": percent_salary_hike,
        "PerformanceRating": performance_rating,
        "RelationshipSatisfaction": relationship_satisfaction,
        "StockOptionLevel": stock_option_level,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times_last_year,
        "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_last_promotion,
        "YearsWithCurrManager": years_with_curr_manager,
    }

    try:
        # Create full input dataframe from payload
        input_df = pd.DataFrame([payload])
        
        # Ensure categorical variables match dummy columns and all expected features are present in correct order
        encoded_df = pd.get_dummies(input_df)
        for col in features:
            if col not in encoded_df.columns:
                encoded_df[col] = 0
        
        # Reorder columns explicitly to match feature_names array
        final_input_df = encoded_df[features]
        
        # Make predictions using the loaded pkl model
        prediction = model.predict(final_input_df)
        prediction_proba = model.predict_proba(final_input_df)
        
        # Determine risk level and probability values
        pred_val = prediction[0]
        if pred_val == 1 or pred_val == "Yes":
            risk = "High"
            prob = float(prediction_proba[0][1]) * 100
        else:
            risk = "Low"
            prob = float(prediction_proba[0][0]) * 100 if len(prediction_proba[0]) > 1 else 0.0

        st.markdown("---")
        st.subheader("Assessment Result")
        
        # Display risk level card and data visualization progress bar
        if risk == "High":
            st.error(f"**Risk Level: {risk}**")
        elif risk == "Medium":
            st.warning(f"**Risk Level: {risk}**")
        else:
            st.success(f"**Risk Level: {risk}**")

        st.write(f"**Attrition Probability:** {prob:.1f}%")
        st.progress(int(prob))
            
    except Exception as e:
        st.error(f"Prediction Error: {str(e)}")

