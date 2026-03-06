from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and encoder
model = joblib.load("disease_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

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

        # ORDER MUST MATCH TRAINING DATA
        features = [[
            age, fever, cough, fatigue,
            headache, chest_pain, bp,
            glucose, nausea
        ]]

        prediction = model.predict(features)
        disease = label_encoder.inverse_transform(prediction)[0]

        return render_template("result.html", disease=disease)

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)
