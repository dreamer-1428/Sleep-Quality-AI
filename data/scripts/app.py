import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import datetime
import os

st.set_page_config(page_title="Sleep Well AI", page_icon="🌙", layout="centered")

st.markdown("""
    <style>
    .main { background-color: #F5F7FF; }
    .stButton>button { 
        background-color: #6C63FF; 
        color: white; 
        border-radius: 20px; 
        width: 100%;
        font-weight: bold;
    }
    h1 { color: #483D8B; font-family: 'Poppins', sans-serif; text-align: center; }
    .stSelectbox, .stSlider, .stNumberInput { font-family: 'Roboto', sans-serif; }
    </style>
    """, unsafe_allow_html=True)

script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'Sleep_health_and_lifestyle_dataset.csv')


@st.cache_data
def train_model():
    df = pd.read_csv(data_path)
    df['Label'] = df['Quality of Sleep'].apply(lambda x: 'Good' if x >= 8 else ('Average' if x >= 6 else 'Poor'))

    features = ['Sleep Duration', 'Physical Activity Level', 'Stress Level', 'Heart Rate', 'Daily Steps']
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(df[features], df['Label'])
    return model


model = train_model()
st.title("🌙 Sleep Quality Predictor")
st.write("---")
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🏃 Activity & Habits")
    exercise = st.number_input("Exercise Duration (Minutes)", min_value=0, max_value=300, value=30)
    screen_time = st.number_input("Screen Time Before Bed (Minutes)", min_value=0, max_value=480, value=60)
    caffeine = st.selectbox("Caffeine Intake", ["None", "Low", "Moderate", "High"])
    stress = st.slider("Stress Level (0–10)", 0, 10, 5)
    mood = st.selectbox("Mood Before Sleep", ["Happy", "Neutral", "Sad", "Anxious"])

with col2:
    st.markdown("### 🛌 Sleep Details")
    bedtime = st.time_input("Bedtime", datetime.time(22, 0))
    wake_time = st.time_input("Wake-up Time", datetime.time(6, 0))
    duration = (datetime.datetime.combine(datetime.date.today(), wake_time) -
                datetime.datetime.combine(datetime.date.today(), bedtime)).seconds / 3600
    if duration < 0: duration += 24  # Handle overnight sleep

    st.info(f"Calculated Sleep Duration: **{duration:.1f} hours**")

    interruptions = st.radio("Sleep Interruptions (Woke up?)", ["No", "Yes"])
    steps = st.number_input("Daily Steps", min_value=0, max_value=30000, value=5000)
st.write("---")
if st.button("Predict Sleep Quality ✨"):
    input_data = pd.DataFrame([[duration, exercise, stress, 72, steps]],
                              columns=['Sleep Duration', 'Physical Activity Level', 'Stress Level', 'Heart Rate',
                                       'Daily Steps'])

    prediction = model.predict(input_data)[0]
    if prediction == 'Good':
        st.success(f"### Predicted Sleep Quality: {prediction} 🌟")
        st.balloons()
        st.write("**Suggestion:** Excellent habits! Keep your consistent bedtime to maintain this.")
    elif prediction == 'Average':
        st.warning(f"### Predicted Sleep Quality: {prediction} 😴")
        st.write(
            f"**Suggestion:** Your {screen_time} mins of screen time might be the cause. Try reading a book instead.")
    else:
        st.error(f"### Predicted Sleep Quality: {prediction} ⚠️")
        st.write("**Suggestion:** High stress and interruptions detected. Try 10 minutes of meditation before bed.")
st.subheader("📊 Weekly Sleep Trend")
trend_data = pd.DataFrame({
    'Day': ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
    'Score': [7, 6, 8, 5, 7, 9, 8]
})
st.line_chart(trend_data.set_index('Day'))