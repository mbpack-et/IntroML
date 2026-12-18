import joblib
import pandas as pd
import streamlit as st

from features import CATEGORIES, prepare

st.set_page_config(page_title="Student Absences Predictor", page_icon="🎓", layout="wide")


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #07152f;
    --blue: #2f7cf6;
    --cyan: #69d6ff;
    --ink: #dceaff;
    --muted: #91a7c9;
    --glass: rgba(12, 35, 78, 0.72);
}

html, body, [class*="css"] {
    font-family: "Manrope", "Segoe UI", sans-serif;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 78% 8%, rgba(47, 124, 246, 0.32), transparent 22rem),
        radial-gradient(circle at 12% 84%, rgba(37, 194, 224, 0.12), transparent 24rem),
        linear-gradient(135deg, #050d20 0%, #091938 58%, #0b2248 100%);
}

[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(127, 181, 255, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(127, 181, 255, 0.035) 1px, transparent 1px);
    background-size: 52px 52px;
    mask-image: linear-gradient(to bottom, black, transparent 82%);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 3.5rem;
}

.hero {
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(145, 190, 255, 0.16);
    border-radius: 24px;
    padding: 30px 34px;
    margin-bottom: 18px;
    background: linear-gradient(135deg, rgba(18, 52, 105, 0.88), rgba(9, 27, 61, 0.62));
    box-shadow: 0 24px 70px rgba(2, 11, 30, 0.38);
    backdrop-filter: blur(18px);
}

.hero::after {
    content: "";
    position: absolute;
    width: 280px;
    height: 280px;
    right: -110px;
    top: -160px;
    border-radius: 50%;
    background: rgba(89, 174, 255, 0.18);
    filter: blur(10px);
}

.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    color: #9bcaff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

.eyebrow-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #58d7ff;
    box-shadow: 0 0 18px #58d7ff;
}

.hero h1 {
    margin: 8px 0 8px;
    color: #f4f8ff;
    font-size: clamp(34px, 4vw, 52px);
    line-height: 1.05;
    letter-spacing: -0.04em;
}

.hero p {
    max-width: 760px;
    margin: 0;
    color: #a9bcda;
    font-size: 15px;
    line-height: 1.7;
}

[data-testid="stTabs"] {
    border: 1px solid rgba(145, 190, 255, 0.13);
    border-radius: 20px;
    padding: 8px 14px 16px;
    background: rgba(7, 24, 55, 0.58);
    box-shadow: 0 18px 50px rgba(1, 8, 24, 0.22);
    backdrop-filter: blur(16px);
}

[data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(2, 12, 32, 0.42);
    border-radius: 14px;
    padding: 5px;
}

[data-baseweb="tab"] {
    height: 46px;
    color: #94a9ca;
    border-radius: 10px;
    font-weight: 700;
}

[aria-selected="true"][data-baseweb="tab"] {
    color: #ffffff;
    background: linear-gradient(135deg, rgba(47, 124, 246, 0.85), rgba(61, 159, 235, 0.45));
    box-shadow: 0 8px 24px rgba(35, 109, 210, 0.22);
}

[data-testid="stTabContent"] {
    padding: 18px 8px 2px;
}

[data-testid="stWidgetLabel"] p {
    color: #bfd0ea;
    font-size: 13px;
    font-weight: 700;
}

[data-baseweb="select"] > div,
[data-baseweb="base-input"] {
    background: rgba(11, 38, 82, 0.72) !important;
    border-color: rgba(139, 184, 245, 0.16) !important;
    border-radius: 11px !important;
    color: #edf5ff !important;
}

[data-baseweb="select"] span,
[data-baseweb="base-input"] input {
    color: #edf5ff !important;
}

div[data-testid="stSlider"] [data-baseweb="slider"] div[data-testid="stThumbValue"] {
    color: #dfeeff;
}

.stSlider [role="slider"] {
    background: #77baff !important;
    box-shadow: 0 0 16px rgba(119, 186, 255, 0.55) !important;
}

.stSlider [data-testid="stMarkdownContainer"] p {
    color: #91a7c9;
}

div[data-testid="stButton"] > button {
    min-height: 46px;
    border-radius: 12px;
    border: 1px solid rgba(150, 196, 255, 0.14);
    color: #dfeaff;
    background: rgba(20, 54, 105, 0.72);
    font-weight: 800;
    transition: 180ms ease;
}

div[data-testid="stButton"] > button:hover {
    border-color: rgba(126, 193, 255, 0.44);
    background: rgba(31, 78, 145, 0.82);
    transform: translateY(-1px);
}

div[data-testid="stButton"] > button[kind="primary"] {
    border: none;
    background: linear-gradient(135deg, #397ef5 0%, #62b8ee 100%);
    color: white;
    box-shadow: 0 14px 34px rgba(47, 124, 246, 0.30);
}

div[data-testid="stButton"] > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #4b8cff 0%, #72c8f5 100%);
    box-shadow: 0 18px 40px rgba(47, 124, 246, 0.38);
}

.result-card {
    display: grid;
    grid-template-columns: auto 1fr;
    align-items: center;
    gap: 22px;
    border: 1px solid rgba(137, 201, 255, 0.20);
    border-radius: 22px;
    padding: 24px 28px;
    margin: 18px 0 8px;
    background: linear-gradient(135deg, rgba(31, 94, 173, 0.40), rgba(8, 31, 70, 0.82));
    box-shadow: 0 20px 55px rgba(3, 15, 38, 0.30);
    backdrop-filter: blur(18px);
}

.result-number {
    min-width: 118px;
    color: #ffffff;
    font-size: 48px;
    font-weight: 800;
    letter-spacing: -0.06em;
    text-align: center;
}

.result-number span {
    display: block;
    color: #9cc9ff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.result-copy strong {
    display: block;
    color: #edf5ff;
    font-size: 18px;
    margin-bottom: 5px;
}

.result-copy p {
    margin: 0;
    color: #9fb2cf;
    font-size: 13px;
    line-height: 1.65;
}

[data-testid="stCaptionContainer"] {
    color: #7f96b8;
}

hr {
    border-color: rgba(141, 183, 239, 0.10);
}
</style>
""", unsafe_allow_html=True)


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

st.markdown("""
<section class="hero">
  <div class="eyebrow"><span class="eyebrow-dot"></span>Predictive model</div>
  <h1>Student Absences</h1>
  <p>Estimate how many classes a student may miss during the school year.
  The SVR model was trained on 649 students from the UCI Student Performance dataset.</p>
</section>
""", unsafe_allow_html=True)

left, right = st.columns(2)
left.button("Example · Low absences", on_click=fill, args=(EXAMPLE_LOW,), width="stretch")
right.button("Example · High absences", on_click=fill, args=(EXAMPLE_HIGH,), width="stretch")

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

if st.button("Predict absences", type="primary", width="stretch"):
    prediction = max(0.0, load_model().predict(prepare(pd.DataFrame([values])))[0])
    st.session_state["prediction"] = prediction

prediction = st.session_state.get("prediction")
if prediction is not None:
    st.markdown(f"""
    <div class="result-card">
      <div class="result-number">{prediction:.1f}<span>classes</span></div>
      <div class="result-copy">
        <strong>Predicted absences</strong>
        <p>Average in the dataset: 3.7 classes · Median: 2 classes.<br>
        Rough estimate · Typical test error: about 3 classes (MAE 3.06).</p>
      </div>
    </div>
    """, unsafe_allow_html=True)
