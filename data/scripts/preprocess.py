import pandas as pd
import os

# This finds the absolute path to your CSV file
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'Sleep_health_and_lifestyle_dataset.csv')


def load_and_clean_data():
    try:
        df = pd.read_csv(data_path)
        print("✅ Success! Dataset loaded correctly.")
        print("\nDataset Columns:")
        print(df.columns.tolist())
        print("\nFirst 5 rows of your data:")
        print(df.head())

        return df
    except Exception as e:
        print(f"❌ An error occurred: {e}")
        return None

if __name__ == "__main__":
    load_and_clean_data()