from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load complete pipeline
model = joblib.load("house_price_pipeline_complete.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]

    return jsonify({
        "predicted_price": round(float(prediction), 2)
    })


if __name__ == "__main__":
    app.run(debug=True)
    