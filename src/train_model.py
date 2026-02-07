import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

df = pd.read_csv("data/signal_data.csv")

X = df.drop("Quality", axis=1)
y = LabelEncoder().fit_transform(df["Quality"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    random_state=42
)

rf.fit(X_train, y_train)

joblib.dump(rf, "models/random_forest_model.pkl")
print("Model trained and saved")
