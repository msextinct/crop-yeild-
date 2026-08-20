import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

import joblib

# 1. LOAD DATA
df = pd.read_excel("crop_yield..xlsx")

# 2. CLEAN DATA
df.fillna(df.mean(numeric_only=True), inplace=True)

df.drop(['Rainfall_climate', 'Temp', 'Humidity'], axis=1, inplace=True, errors='ignore')

# 3. ENCODE
le_state = LabelEncoder()
le_district = LabelEncoder()
le_crop = LabelEncoder()

df['state'] = le_state.fit_transform(df['state'])
df['district'] = le_district.fit_transform(df['district'])
df['crop'] = le_crop.fit_transform(df['crop'])

# 4. SPLIT
X = df.drop('yield_kg_ha', axis=1)
y = df['yield_kg_ha']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 5. SCALE
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. TRAIN MODEL
model = RandomForestRegressor()
model.fit(X_train, y_train)

# 7. EVALUATE
y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# 8. SAVE MODEL
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le_state, "le_state.pkl")
joblib.dump(le_district, "le_district.pkl")
joblib.dump(le_crop, "le_crop.pkl")

print("Model saved successfully!")