import joblib
import pandas as pd
import streamlit as st

from features import CATEGORIES, prepare

st.set_page_config(page_title="Student Absences Predictor", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")  # trained once in train.py, never retrained here


# two real students from the test set
EXAMPLE_LOW = dict(
    school="MS", sex="F", age=15, address="R", famsize="LE3", Pstatus="T", Medu=2, Fedu=2,
    Mjob="other", Fjob="other", reason="other", guardian="father", traveltime=1, studytime=3,
    failures=0, schoolsup="yes", famsup="yes", paid="no", activities="no", nursery="yes",
    higher="yes", internet="no", romantic="no", famrel=4, freetime=4, goout=3, Dalc=2, Walc=2,
    health=5, G1=14, G2=11, G3=12)
EXAMPLE_HIGH = dict(
    school="GP", sex="F", age=19, address="U", famsize="LE3", Pstatus="A", Medu=2, Fedu=3,
    Mjob="at_home", Fjob="other", reason="home", guardian="other", traveltime=2, studytime=1,
    failures=1, schoolsup="no", famsup="no", paid="no", activities="no", nursery="yes",
    higher="no", internet="yes", romantic="no", famrel=2, freetime=2, goout=3, Dalc=3, Walc=4,
    health=5, G1=10, G2=11, G3=11)

for key, value in EXAMPLE_LOW.items():
    st.session_state.setdefault(key, value)


def fill(example):
    st.session_state.update(example)


def pick(label, key, options, names=None):
    return st.selectbox(label, options, key=key, format_func=lambda v: (names or {}).get(v, v))


def scale(label, key, low=1, high=5):
    return st.slider(label, low, high, key=key)


YES_NO = {"yes": "Yes", "no": "No"}
EDU = {0: "None", 1: "Primary (4th grade)", 2: "5th–9th grade", 3: "Secondary", 4: "Higher"}
JOB = {"at_home": "At home", "health": "Health care", "other": "Other",
       "services": "Civil services", "teacher": "Teacher"}

st.title("🎓 Student Absences Predictor")
st.write("This app predicts how many classes a student will miss during the school year. "
         "The model (SVR) was trained on 649 students from the UCI Student Performance dataset.")

left, right = st.columns(2)
left.button("Load example 1: low absences", on_click=fill, args=(EXAMPLE_LOW,), width="stretch")
right.button("Load example 2: high absences", on_click=fill, args=(EXAMPLE_HIGH,), width="stretch")

values = {}
student, lifestyle, family = st.tabs(["Student and school", "Lifestyle", "Family and support"])

with student:
    a, b = st.columns(2)
    with a:
        values["school"] = pick("School", "school", ["GP", "MS"],
                                {"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"})
        values["sex"] = pick("Sex", "sex", ["F", "M"], {"F": "Female", "M": "Male"})
        values["age"] = scale("Age", "age", 15, 22)
        values["failures"] = scale("Past class failures", "failures", 0, 3)
        values["studytime"] = pick("Weekly study time", "studytime", [1, 2, 3, 4],
                                   {1: "Under 2 h", 2: "2–5 h", 3: "5–10 h", 4: "Over 10 h"})
        values["higher"] = pick("Wants higher education", "higher", ["yes", "no"], YES_NO)
    with b:
        values["G1"] = scale("Grade, period 1 (G1)", "G1", 0, 20)
        values["G2"] = scale("Grade, period 2 (G2)", "G2", 0, 20)
        values["G3"] = scale("Final grade (G3)", "G3", 0, 20)
        values["reason"] = pick("Reason for choosing the school", "reason", CATEGORIES["reason"],
                                {"course": "Course preference", "home": "Close to home",
                                 "other": "Other", "reputation": "School reputation"})
        values["traveltime"] = pick("Travel time to school", "traveltime", [1, 2, 3, 4],
                                    {1: "Under 15 min", 2: "15–30 min", 3: "30–60 min", 4: "Over 1 h"})

with lifestyle:
    st.caption("1 = very low / very bad, 5 = very high / very good")
    a, b = st.columns(2)
    with a:
        values["goout"] = scale("Going out with friends", "goout")
        values["Dalc"] = scale("Alcohol use on workdays", "Dalc")
        values["Walc"] = scale("Alcohol use on weekends", "Walc")
        values["freetime"] = scale("Free time after school", "freetime")
    with b:
        values["health"] = scale("Current health", "health")
        values["activities"] = pick("Extra-curricular activities", "activities", ["yes", "no"], YES_NO)
        values["romantic"] = pick("In a romantic relationship", "romantic", ["yes", "no"], YES_NO)
        values["internet"] = pick("Internet at home", "internet", ["yes", "no"], YES_NO)

with family:
    a, b = st.columns(2)
    with a:
        values["address"] = pick("Home address", "address", ["U", "R"], {"U": "Urban", "R": "Rural"})
        values["famsize"] = pick("Family size", "famsize", ["LE3", "GT3"],
                                 {"LE3": "3 or fewer", "GT3": "More than 3"})
        values["Pstatus"] = pick("Parents live", "Pstatus", ["T", "A"], {"T": "Together", "A": "Apart"})
        values["Medu"] = pick("Mother's education", "Medu", [0, 1, 2, 3, 4], EDU)
        values["Fedu"] = pick("Father's education", "Fedu", [0, 1, 2, 3, 4], EDU)
        values["Mjob"] = pick("Mother's job", "Mjob", CATEGORIES["Mjob"], JOB)
        values["Fjob"] = pick("Father's job", "Fjob", CATEGORIES["Fjob"], JOB)
    with b:
        values["guardian"] = pick("Guardian", "guardian", CATEGORIES["guardian"],
                                  {"father": "Father", "mother": "Mother", "other": "Other"})
        values["famrel"] = scale("Quality of family relationships", "famrel")
        values["schoolsup"] = pick("Extra school support", "schoolsup", ["yes", "no"], YES_NO)
        values["famsup"] = pick("Family study support", "famsup", ["yes", "no"], YES_NO)
        values["paid"] = pick("Extra paid classes", "paid", ["yes", "no"], YES_NO)
        values["nursery"] = pick("Attended nursery school", "nursery", ["yes", "no"], YES_NO)

if st.button("Predict", type="primary", width="stretch"):
    prediction = max(0.0, load_model().predict(prepare(pd.DataFrame([values])))[0])
    st.success(f"### Predicted absences: {prediction:.1f} classes")
    st.caption("For comparison, the average in the data is 3.7 and the median is 2. "
               "This is a rough estimate: the typical error is about 3 classes (test MAE 3.06), "
               "so it should not be used to make decisions about a student.")
