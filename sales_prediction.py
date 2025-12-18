import os
'''print("EXECUTING FILE:", __file__)
print("CURRENT WORKING DIR:", os.getcwd())'''

from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load model & feature list
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#print("FILES IN BASE_DIR:")
#print(os.listdir(BASE_DIR))

model = joblib.load(os.path.join(BASE_DIR, "sales_model.pkl"))
features = joblib.load(os.path.join(BASE_DIR, "features.pkl"))


def preprocess_raw(raw_input: dict):
    """
    Converts raw input (original dataset format)
    into model-ready dataframe
    """
    df = pd.DataFrame([raw_input])

    # One-hot encode categorical variables
    df_encoded = pd.get_dummies(df, drop_first=True)

    # Align with training features
    df_encoded = df_encoded.reindex(columns=features, fill_value=0)

    return df_encoded

@app.route("/")
def hello_world():
    return "<p>Hello, World!</p>"

@app.route("/predict", methods=["POST"])
def predict_sales():
    try:
        raw_input = request.get_json()
        processed_input = preprocess_raw(raw_input)

        prediction = model.predict(processed_input)

        return jsonify({
            "Predicted_Sales": float(prediction[0])
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(debug=True)


