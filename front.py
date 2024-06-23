import pickle
import streamlit as st
from streamlit_option_menu import option_menu
import numpy as np
import pandas as pd





# Load saved models
diabetes_model = pickle.load(open('C:/Users/91910/OneDrive/Desktop/mdp/diabetes_model.sav', 'rb'))
diabetes_model_scaler = pickle.load(open('C:/Users/91910/OneDrive/Desktop/mdp/diabetes_model_scaler.sav', 'rb'))
heart_disease_model = pickle.load(open('C:/Users/91910/OneDrive/Desktop/mdp/heart_disease_model.sav', 'rb'))
parkinsons_model = pickle.load(open('C:/Users/91910/OneDrive/Desktop/mdp/parkinsons_model.sav', 'rb'))




# Sidebar for navigation
with st.sidebar:
    selected = option_menu('multiple disease prediction system',
        ['Diabetes Prediction', 'Heart Disease Prediction', 'Parkinsons Disease Prediction'],
        menu_icon='hospital-fill',
        icons=['activity', 'heart', 'person-fill'],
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
    
    # Streamlit webpage
    st.title('Diabetes Prediction')

    # Input fields
    st.header('Patient Information')
    pregnancies = st.number_input('Pregnancies', min_value=0, max_value=20, value=0)
    glucose = st.number_input('Glucose', min_value=0, max_value=200, value=0)
    blood_pressure = st.number_input('Blood Pressure', min_value=0, max_value=140, value=0)
    skin_thickness = st.number_input('Skin Thickness', min_value=0, max_value=100, value=0)
    insulin = st.number_input('Insulin', min_value=0, max_value=900, value=0)
    bmi = st.number_input('BMI', min_value=0.0, max_value=70.0, value=0.0)
    dpf = st.number_input('Diabetes Pedigree Function', min_value=0.0, max_value=2.5, value=0.0)
    age = st.number_input('Age', min_value=0, max_value=120, value=0)

    # Prediction button
    if st.button('Predict'):
        # Create a DataFrame for input values
        input_data = pd.DataFrame({
            'Pregnancies': [pregnancies],
            'Glucose': [glucose],
            'BloodPressure': [blood_pressure],
            'SkinThickness': [skin_thickness],
            'Insulin': [insulin],
            'BMI': [bmi],
            'DiabetesPedigreeFunction': [dpf],
            'Age': [age]
        })

        # Scale the input data
        input_data_scaled = diabetes_model_scaler.transform(input_data)

        # Make prediction
        prediction_prob = diabetes_model.predict_proba(input_data_scaled)[:, 1][0]
        prediction = diabetes_model.predict(input_data_scaled)[0]

        # Display the result
        st.subheader('Prediction')
        st.write(f'The probability of having diabetes is {prediction_prob:.2f}')
        st.write(f'Prediction: {"Diabetes" if prediction == 1 else "No Diabetes"}')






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

        
   
