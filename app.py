from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/floods.save")
scaler = joblib.load("models/transform.save")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict")
def predict():
    return render_template("index.html")


@app.route("/result", methods=["POST"])
def result():

    Temp = float(request.form["Temp"])
    Humidity = float(request.form["Humidity"])
    CloudCover = float(request.form["CloudCover"])
    ANNUAL = float(request.form["ANNUAL"])
    JanFeb = float(request.form["JanFeb"])
    MarMay = float(request.form["MarMay"])
    JunSep = float(request.form["JunSep"])
    OctDec = float(request.form["OctDec"])
    avgjune = float(request.form["avgjune"])
    sub = float(request.form["sub"])

    values = np.array([[
        Temp,
        Humidity,
        CloudCover,
        ANNUAL,
        JanFeb,
        MarMay,
        JunSep,
        OctDec,
        avgjune,
        sub
    ]])

    values = scaler.transform(values)

    prediction = model.predict(values)

    if prediction[0] == 1:
        return render_template("chance.html")

    return render_template("no_chance.html")


import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)