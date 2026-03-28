import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os


class SleepAIPipeline:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.features = ['Sleep Duration', 'Physical Activity Level', 'Stress Level', 'Heart Rate', 'Daily Steps']

    def run_preprocessing(self):
        print("🛠️  Stage 1: Preprocessing Data...")
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Cannot find CSV at {self.file_path}")

        self.df = pd.read_csv(self.file_path)
        # Creating the target labels (Good, Average, Poor)
        self.df['Label'] = self.df['Quality of Sleep'].apply(
            lambda x: 'Good' if x >= 8 else ('Average' if x >= 6 else 'Poor')
        )
        print(f"✅ Data loaded. Dataset size: {self.df.shape}")

    def train_and_evaluate(self):
        print("\n🧠 Stage 2: Training Machine Learning Model...")
        X = self.df[self.features]
        y = self.df['Label']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train)

        predictions = self.model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        print(f"🎯 Model Accuracy: {acc * 100:.2f}%")

        self.cm = confusion_matrix(y_test, predictions, labels=sorted(y.unique()))
        self.class_names = sorted(y.unique())

    def generate_visuals(self):
        print("\n📊 Stage 3: Generating Visualizations...")
        plt.style.use('seaborn-v0_8-muted')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        importances = pd.Series(self.model.feature_importances_, index=self.features)
        importances.sort_values().plot(kind='barh', ax=ax1, color='#6C63FF')
        ax1.set_title('Key Sleep Factors')

        sns.heatmap(self.cm, annot=True, fmt='d', cmap='Purples',
                    xticklabels=self.class_names, yticklabels=self.class_names, ax=ax2)
        ax2.set_title('Model Accuracy (Confusion Matrix)')

        plt.tight_layout()
        print("📈 Showing charts... (Close the window to continue to Prediction)")
        plt.show()

    def predict_user_input(self):
        print("\n" + "=" * 30)
        print("🔮 Stage 4: Interactive Prediction")
        print("=" * 30)

        try:
            dur = float(input("Enter Sleep Duration (hrs): "))
            act = float(input("Enter Activity Level (0-100): "))
            stress = float(input("Enter Stress Level (1-10): "))
            hr = float(input("Enter Heart Rate (BPM): "))
            steps = float(input("Enter Daily Steps: "))
            screen = float(input("Enter Screen Time (mins): "))

            user_data = pd.DataFrame([[dur, act, stress, hr, steps]], columns=self.features)
            res = self.model.predict(user_data)[0]

            print(f"\n✨ RESULT: Your Sleep Quality is {res.upper()}")

            print("\n💡 SUGGESTIONS:")
            if screen > 60: print("- 📱 Limit screen time to improve melatonin.")
            if stress > 7: print("- 🧘 Consider meditation to lower stress.")
            if res != 'Good': print("- 🛌 Try adjusting room temperature for better rest.")

        except ValueError:
            print("❌ Invalid input. Please enter numbers only.")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_csv = os.path.join(script_dir, '..', 'Sleep_health_and_lifestyle_dataset.csv')
    app = SleepAIPipeline(data_csv)
    app.run_preprocessing()
    app.train_and_evaluate()
    app.generate_visuals()
    app.predict_user_input()