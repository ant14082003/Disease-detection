import pickle
import streamlit as st
from streamlit_option_menu import option_menu
import numpy as np





# Load saved models
diabetes_model = pickle.load(open('C:/Users/91910/OneDrive/Desktop/mdp/trained_model.sav', 'rb'))
heart_disease_model = pickle.load(open('C:/Users/91910/OneDrive/Desktop/mdp/heart_disease_model.sav', 'rb'))
parkinsons_model = pickle.load(open('C:/Users/91910/OneDrive/Desktop/mdp/parkinsons_model.sav', 'rb'))







# Sidebar for navigation
with st.sidebar:
    selected = option_menu(
        'Multiple Disease Prediction System',
        ['Diabetes Prediction', 'Heart Disease Prediction', 'Parkinsons Disease Prediction'],
        icons=['activity', 'heart', 'lungs-fill'],
        default_index=0
    )

# Diabetes Prediction Page
if selected == 'Diabetes Prediction':
    # Apply custom CSS for background image
    page_bg_img = '''
    <style>
    body {
        background-image: url("https://thedaily.case.edu/wp-content/uploads/2023/12/glucose-meter-diabetes-feat.jpg");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    .stApp {
        background: rgba(255, 255, 255, 0);
        padding: 20px;
        border-radius: 10px;
    }
    </style>
    '''

    st.markdown(page_bg_img, unsafe_allow_html=True)
    
    st.title('Diabetes Prediction using ML')
    
    # Input fields for user data
    pregnancies = st.number_input('Number of Pregnancies', min_value=0, max_value=20, step=1)
    glucose = st.number_input('Glucose Level', min_value=0, max_value=200)
    blood_pressure = st.number_input('Blood Pressure value', min_value=0, max_value=150)
    skin_thickness = st.number_input('Skin Thickness value', min_value=0, max_value=100)
    insulin = st.number_input('Insulin Level', min_value=0, max_value=900)
    bmi = st.number_input('BMI value', min_value=0.0, max_value=70.0)
    dpf = st.number_input('Diabetes Pedigree Function value', min_value=0.0, max_value=2.5)
    age = st.number_input('Age', min_value=0, max_value=120, step=1)
    
    if st.button('Predict Diabetes'):
        # Prepare the input data
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
        # Make prediction
        prediction = diabetes_model.predict(input_data)
        probability = diabetes_model.predict_proba(input_data)[0][1]
        if prediction[0] == 1:
            st.write(f"The person is likely to have diabetes with a probability of {probability:.2f}.")
        else:
            st.write(f"The person is not likely to have diabetes with a probability of {probability:.2f}.")

# Heart Disease Prediction Page
if selected == 'Heart Disease Prediction':
    
    # Apply custom CSS for background image
    page_bg_img = '''
    <style>
    body {
        background-image: url("https://media.licdn.com/dms/image/D5612AQHe7vRE3UNj0w/article-cover_image-shrink_720_1280/0/1693010842632?e=2147483647&v=beta&t=H45Ys7yIq-fJK83QEBAkl4ptWXl5Q44K4YMjuQpZA-k");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    .stApp {
        background: rgba(255, 255, 255, 0);
        padding: 20px;
        border-radius: 10px;
    }
    </style>
    '''

    st.markdown(page_bg_img, unsafe_allow_html=True)
    
    st.title('Heart Disease Prediction using ML')
    
    # Input fields for user data
    age = st.number_input('Age', min_value=0, max_value=120, step=1)
    sex = st.selectbox('Sex', options=[0, 1])  # 0: Female, 1: Male
    cp = st.selectbox('Chest Pain Type', options=[0, 1, 2, 3])
    trestbps = st.number_input('Resting Blood Pressure', min_value=0, max_value=200)
    chol = st.number_input('Serum Cholestoral in mg/dl', min_value=0, max_value=600)
    fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl', options=[0, 1])  # 0: False, 1: True
    restecg = st.selectbox('Resting Electrocardiographic results', options=[0, 1, 2])
    thalach = st.number_input('Maximum Heart Rate achieved', min_value=0, max_value=220)
    exang = st.selectbox('Exercise Induced Angina', options=[0, 1])
    oldpeak = st.number_input('ST depression induced by exercise', min_value=0.0, max_value=10.0)
    slope = st.selectbox('Slope of the peak exercise ST segment', options=[0, 1, 2])
    ca = st.selectbox('Major vessels colored by flourosopy', options=[0, 1, 2, 3, 4])
    thal = st.selectbox('Thalassemia', options=[0, 1, 2, 3])
    
    if st.button('Predict Heart Disease'):
        # Prepare the input data
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
        # Make prediction
        prediction = heart_disease_model.predict(input_data)
        probability = heart_disease_model.predict_proba(input_data)[0][1]
        if prediction[0] == 1:
            st.write(f"The person is likely to have heart disease with a probability of {probability:.2f}.")
        else:
            st.write(f"The person is not likely to have heart disease with a probability of {probability:.2f}.")

# Lung Cancer Prediction Page
if selected == 'Parkinsons Disease Prediction':
    st.title('Parkinsons disease Prediction using ML')
    # Add input fields and prediction logic here
    st.write("Parkinsons disease prediction is under development.")

