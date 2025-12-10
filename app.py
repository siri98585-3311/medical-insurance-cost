from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__, template_folder='./templates', static_folder='./static')

# Load the model from the pickle file
Pkl_Filename = "D:/final final/Medical-Cost-Prediction-master/Medical-Cost-Prediction-master/xgmodel.pkl"
with open(Pkl_Filename, 'rb') as file:  
    model = pickle.load(file)

@app.route('/')
def hello_world():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    errors = []

    try:
        # Get values from form
        age = float(request.form['age'])
        gender = int(request.form['Gender'])
        bmi = float(request.form['bmi'])
        children = int(request.form['children'])
        smoker = int(request.form['smoker'])
        region = int(request.form['region'])

        # Validate gender input
        if gender not in [0, 1]:
            errors.append('Invalid gender value. Please enter 0 for Male or 1 for Female.')

        # Validate age input
        # if age < 18:
        #     errors.append('Age must be 18 or older.')
        if age < 18 or age > 100:
            errors.append('Age must be between 18 and 100 (inclusive).')


        # Validate BMI input
        if not (18.5 <= bmi <= 100):  # Set the upper limit for BMI to 100
            errors.append('BMI must be between 18.5 and 100 for valid input.')

        # Validate children input
        if children not in [0, 1, 2, 3, 4 ,5 ,6, 7, 8, 9, 10]:
            errors.append('Invalid value for children. Please enter 0 or 1.')

        # Validate smoker input
        if smoker not in [0, 1]:
            errors.append('Invalid value for smoker. Please enter 0 or 1.')

        # Validate region input
        if region not in [0, 1, 2, 3]:
            errors.append('Invalid value for region. Please enter 0, 1, 2, or 3.')

        # If there are any validation errors, render the error messages
        if errors:
            return render_template('op.html', pred='\n'.join(errors))

        # Create feature array for prediction
        features = np.array([age, gender, bmi, children, smoker, region]).reshape(1, -1)

        # Perform prediction using the model
        predicted_amount = model.predict(features)[0]

        # Display prediction result
        return render_template('op.html', pred=f'Expected amount: {predicted_amount:.3f}')

    except ValueError:
        errors.append('Invalid input. Please provide numeric values.')
        return render_template('op.html', pred='\n'.join(errors))

if __name__ == '__main__':
    app.run(debug=True)
