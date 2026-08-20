from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
le_state = joblib.load("le_state.pkl")
le_district = joblib.load("le_district.pkl")
le_crop = joblib.load("le_crop.pkl")

# ===============================
# ROUTES
# ===============================

@app.route('/')
def home():
    return render_template("home.html")

@app.route('/predict_page')
def predict_page():
    return render_template("index.html")

@app.route('/login')
def login():
    return render_template("login.html")

@app.route('/contact')
def contact():
    return render_template("contact.html")


# ===============================
# PREDICTION
# ===============================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form

        state = le_state.transform([data["state"]])[0]
        district = le_district.transform([data["district"]])[0]
        crop = le_crop.transform([data["crop"]])[0]

        features = np.array([[2024, state, district, 1000, 25, 60,
                              100, 30, 40, 6.5, crop,
                              1007, 50, 10, 10, 3, 1, 7]])

        features = scaler.transform(features)
        prediction = model.predict(features)[0]

        return render_template("index.html",
                               prediction_text=f"{round(prediction,2)} kg/ha")

    except Exception as e:
        return render_template("index.html",
                               prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)