import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the dataset
stu_por = pd.read_csv("student-por.csv", delimiter=";")
stu_mat = pd.read_csv("student-mat.csv", delimiter=";")

# Merging two datasets
stu = pd.concat([stu_por, stu_mat])

# Select features and target variable
X = stu.drop(["G3"], axis=1)
y = stu["G3"]

# Perform label encoding for categorical variables
label_encoder = LabelEncoder()
X_encoded = X.apply(label_encoder.fit_transform)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# Define the base models
base_models = [
    ('lr', LogisticRegression(max_iter=1000, random_state=42)),
    ('K-NN',KNeighborsClassifier(n_neighbors=5)),
    ('DT',DecisionTreeClassifier(max_depth=5, random_state=42)),
    ('NB',GaussianNB()),
    ('RF',RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)),
    ('AdaBoost',AdaBoostClassifier(n_estimators=100, random_state=42)),
    
    # Add other base models here
]

# Initialize the stacking classifier
stacking_classifier = StackingClassifier(estimators=base_models, final_estimator=LogisticRegression())

# Train the stacking classifier
stacking_classifier.fit(X_train, y_train)

# Define route for home page
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Get user input data from the form
        user_input_data = {
            'school': request.form['school'],
            'sex': request.form['sex'],
            'age': int(request.form['age']),
            'address': request.form['address'],
            'famsize': request.form['famsize'],
            'Pstatus': request.form['Pstatus'],
            'Medu': int(request.form['Medu']),  
            'Fedu': int(request.form['Fedu']),  
            'Mjob': request.form['Mjob'],
            'Fjob': request.form['Fjob'],
            'reason': request.form['reason'],
            'guardian': request.form['guardian'],
            'traveltime': int(request.form['traveltime']),  
            'studytime': int(request.form['studytime']),  
            'failures': int(request.form['failures']),  
            'schoolsup': request.form['schoolsup'],
            'famsup': request.form['famsup'],
            'paid': request.form['paid'],
            'activities': request.form['activities'],
            'nursery': request.form['nursery'],
            'higher': request.form['higher'],
            'internet': request.form['internet'],
            'romantic': request.form['romantic'],
            'famrel': int(request.form['famrel']),  
            'freetime': int(request.form['freetime']),  
            'goout': int(request.form['goout']),  
            'Dalc': int(request.form['Dalc']),  
            'Walc': int(request.form['Walc']),  
            'health': int(request.form['health']),  
            'absences': int(request.form['absences']),  
            'G1': int(request.form['G1']),  
            'G2': int(request.form['G2'])   
        }
        user_input_df = pd.DataFrame([user_input_data])

        # Make predictions using the trained model
        predicted_grade = stacking_classifier.predict(user_input_df)[0]
        # Render the result template with predicted grade
        return render_template('result.html', v1=predicted_grade*5)

    # Render the home page template
    return render_template('index1.html')

if __name__ == '__main__':
    app.run(debug=True)
