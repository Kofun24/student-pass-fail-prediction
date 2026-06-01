from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

from src.utils import add_features

MODEL_PATH = Path("models/student_pass_fail_model.joblib")

st.set_page_config(
    page_title="Student Pass/Fail Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Pass/Fail Prediction")
st.write("Enter student details below and predict whether the student will pass or fail.")

if not MODEL_PATH.exists():
    st.error("Model file not found. First run: python 02_train_model.py")
    st.stop()

model_package = joblib.load(MODEL_PATH)
model = model_package["model"]

st.sidebar.header("Student Details")

school = st.sidebar.selectbox("School", ["GP", "MS"])
sex = st.sidebar.selectbox("Sex", ["F", "M"])
age = st.sidebar.slider("Age", 15, 22, 17)
address = st.sidebar.selectbox("Address", ["U", "R"], help="U = Urban, R = Rural")
course = st.sidebar.selectbox("Course", ["math", "portuguese"])

Medu = st.sidebar.slider("Mother Education Level", 0, 4, 2)
Fedu = st.sidebar.slider("Father Education Level", 0, 4, 2)
traveltime = st.sidebar.slider("Travel Time", 1, 4, 1)
studytime = st.sidebar.slider("Study Time", 1, 4, 2)
failures = st.sidebar.slider("Past Class Failures", 0, 4, 0)

schoolsup = st.sidebar.selectbox("School Support", ["yes", "no"])
famsup = st.sidebar.selectbox("Family Support", ["yes", "no"])
paid = st.sidebar.selectbox("Paid Extra Classes", ["yes", "no"])
activities = st.sidebar.selectbox("Extra Activities", ["yes", "no"])
higher = st.sidebar.selectbox("Wants Higher Education", ["yes", "no"])
internet = st.sidebar.selectbox("Internet Access", ["yes", "no"])
romantic = st.sidebar.selectbox("Romantic Relationship", ["yes", "no"])

famrel = st.sidebar.slider("Family Relationship Quality", 1, 5, 4)
freetime = st.sidebar.slider("Free Time", 1, 5, 3)
goout = st.sidebar.slider("Going Out", 1, 5, 3)
Dalc = st.sidebar.slider("Workday Alcohol Consumption", 1, 5, 1)
Walc = st.sidebar.slider("Weekend Alcohol Consumption", 1, 5, 2)
health = st.sidebar.slider("Health", 1, 5, 3)
absences = st.sidebar.slider("Absences", 0, 100, 5)

student_data = pd.DataFrame([{
    "school": school,
    "sex": sex,
    "age": age,
    "address": address,
    "Medu": Medu,
    "Fedu": Fedu,
    "traveltime": traveltime,
    "studytime": studytime,
    "failures": failures,
    "schoolsup": schoolsup,
    "famsup": famsup,
    "paid": paid,
    "activities": activities,
    "higher": higher,
    "internet": internet,
    "romantic": romantic,
    "famrel": famrel,
    "freetime": freetime,
    "goout": goout,
    "Dalc": Dalc,
    "Walc": Walc,
    "health": health,
    "absences": absences,
    "course": course,
}])

student_data = add_features(student_data)

st.subheader("Input Data")
st.dataframe(student_data)

if st.button("Predict Result"):
    prediction = model.predict(student_data)[0]
    probability = model.predict_proba(student_data)[0]

    fail_probability = probability[0]
    pass_probability = probability[1]

    if prediction == 1:
        st.success("Prediction: PASS ✅")
    else:
        st.error("Prediction: FAIL ❌")

    st.write(f"Pass probability: {pass_probability:.2%}")
    st.write(f"Fail probability: {fail_probability:.2%}")