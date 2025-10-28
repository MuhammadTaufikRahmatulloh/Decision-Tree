from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load model
model = joblib.load('diabetes_model.pkl')
model_info = joblib.load('diabetes_model_info.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get form data
    data = {
        'Pregnancies': float(request.form['pregnancies']),
        'Glucose': float(request.form['glucose']),
        'BloodPressure': float(request.form['bloodpressure']),
        'SkinThickness': float(request.form['skinthickness']),
        'Insulin': float(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['dpf']),
        'Age': float(request.form['age'])
    }

    # Create DataFrame
    df = pd.DataFrame([data])

    # Predict
    prediction = model.predict(df)[0]
    proba = model.predict_proba(df)[0]

    result = {
        'prediction': 'Diabetes' if prediction == 1 else 'Tidak Diabetes',
        'proba_no': round(proba[0] * 100, 2),
        'proba_yes': round(proba[1] * 100, 2)
    }

    return render_template('result.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
