from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Safe file loading (important for Render)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "disease_model.pkl")
encoder_path = os.path.join(BASE_DIR, "label_encoder.pkl")

model = joblib.load(model_path)
label_encoder = joblib.load(encoder_path)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    try:
        age = float(request.form["age"])
        fever = float(request.form["fever"])
        cough = float(request.form["cough"])
        fatigue = float(request.form["fatigue"])
        headache = float(request.form["headache"])
        chest_pain = float(request.form["chest_pain"])
        bp = float(request.form["bp"])
        glucose = float(request.form["glucose_level"])
        nausea = float(request.form["nausea"])

        # Feature order must match training
        features = [[
            age, fever, cough, fatigue,
            headache, chest_pain, bp,
            glucose, nausea
        ]]

        prediction = model.predict(features)
        disease = label_encoder.inverse_transform(prediction)[0]

        return render_template("result.html", disease=disease)

    except Exception as e:
        return f"Error: {str(e)}"


# Render requires dynamic port
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
