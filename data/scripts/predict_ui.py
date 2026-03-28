import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'Sleep_health_and_lifestyle_dataset.csv')


def get_suggestions(prediction, screen_time, stress, exercise, caffeine, mood):
    """Generates personalized tips based on user input values."""
    tips = []

    if screen_time > 60:
        tips.append("- 📱 Reduce screen time: Try a book 30 mins before bed to lower blue light exposure.")
    if stress > 7:
        tips.append("- 🧘 High Stress detected: Consider 5-10 minutes of deep breathing or meditation.")
    if exercise < 30:
        tips.append("- 🏃 Physical Activity: Even a 15-minute walk today could improve tonight's deep sleep.")
    if caffeine in ["Moderate", "High"]:
        tips.append("- ☕ Caffeine Alert: Avoid caffeine at least 6 hours before your bedtime.")
    if mood in ["Anxious", "Sad"]:
        tips.append("- ✨ Mood Support: Listening to calm music or journaling might help ease your mind.")

    if not tips:
        if prediction == 'Good':
            tips.append("- ✅ Your habits are excellent! Consistency is key to maintaining this.")
        else:
            tips.append("- 💡 Try adjusting your sleep environment (cooler temp, darker room).")

    return tips


def run_predictor():
    try:
        df = pd.read_csv(data_path)
        df['Label'] = df['Quality of Sleep'].apply(lambda x: 'Good' if x >= 8 else ('Average' if x >= 6 else 'Poor'))

        features = ['Sleep Duration', 'Physical Activity Level', 'Stress Level', 'Heart Rate', 'Daily Steps']
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(df[features], df['Label'])

        print("\n" + "=" * 40)
        print("🌙 SLEEP QUALITY PREDICTOR (CONSOLE)")
        print("=" * 40)
        duration = float(input("1. Sleep Duration (hours): "))
        exercise = float(input("2. Exercise Duration (minutes): "))
        screen_time = float(input("3. Screen Time Before Bed (minutes): "))
        stress = float(input("4. Stress Level (0-10): "))

        print("\nQuick Selections:")
        print("Caffeine: None, Low, Moderate, High")
        caffeine = input("5. Caffeine Intake: ").capitalize()

        print("Mood: Happy, Neutral, Sad, Anxious")
        mood = input("6. Mood Before Sleep: ").capitalize()
        user_data = pd.DataFrame([[duration, exercise, stress, 72, 5000]], columns=features)
        prediction = model.predict(user_data)[0]

        print("\n" + "-" * 40)
        print(f"📊 PREDICTED SLEEP QUALITY: {prediction.upper()}")
        print("-" * 40)

        print("💡 SUGGESTIONS & TIPS:")
        suggestions = get_suggestions(prediction, screen_time, stress, exercise, caffeine, mood)
        for tip in suggestions:
            print(tip)
        print("=" * 40 + "\n")

    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    run_predictor()