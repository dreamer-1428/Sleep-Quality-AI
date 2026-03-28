import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'Sleep_health_and_lifestyle_dataset.csv')

try:
    df = pd.read_csv(data_path)
    print("✅ Success! Data loaded. Starting training...")

    def categorize_sleep(score):
        if score >= 8:
            return 'Good'
        elif score >= 6:
            return 'Average'
        else:
            return 'Poor'


    df['Sleep_Quality_Label'] = df['Quality of Sleep'].apply(categorize_sleep)
    features = ['Sleep Duration', 'Physical Activity Level', 'Stress Level', 'Heart Rate', 'Daily Steps']
    X = df[features]
    y = df['Sleep_Quality_Label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")
    print("\n--- Detailed Performance Report ---")
    print(classification_report(y_test, predictions))

except Exception as e:
    print(f"❌ An error occurred during training: {e}")