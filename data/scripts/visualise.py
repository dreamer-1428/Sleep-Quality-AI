import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'Sleep_health_and_lifestyle_dataset.csv')

try:

    df = pd.read_csv(data_path)
    df['Sleep_Quality_Label'] = df['Quality of Sleep'].apply(
        lambda x: 'Good' if x >= 8 else ('Average' if x >= 6 else 'Poor')
    )

    features = ['Sleep Duration', 'Physical Activity Level', 'Stress Level', 'Heart Rate', 'Daily Steps']
    X = df[features]
    y = df['Sleep_Quality_Label']

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    plt.figure(figsize=(10, 6))
    feat_importances = pd.Series(model.feature_importances_, index=X.columns)
    feat_importances.sort_values().plot(kind='barh', color='#5D3FD3')

    plt.title('Key Factors Affecting Sleep Quality')
    plt.xlabel('Importance Score')
    plt.tight_layout()

    print("📊 Displaying chart...")
    plt.show()

except Exception as e:
    print(f"❌ Error: {e}")