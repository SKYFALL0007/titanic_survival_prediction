from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the model (use ../ because app.py is inside /app)
model = joblib.load("../models/titanic_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        pclass = int(request.form['pclass'])
        sex = int(request.form['sex'])
        age = float(request.form['age'])
        sibsp = int(request.form['sibsp'])
        parch = int(request.form['parch'])
        fare = float(request.form['fare'])
        embarked_q = int(request.form['embarked_q'])
        embarked_s = int(request.form['embarked_s'])

        features = np.array([[pclass, sex, age, sibsp, parch, fare, embarked_q, embarked_s]])
        prediction = model.predict(features)[0]

        result = "🎉 Survived" if prediction == 1 else "💀 Did not survive"
        return render_template('index.html', prediction_text=f"Prediction: {result}")

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)