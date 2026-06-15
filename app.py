
import streamlit as st
import pandas as pd
import joblib

# Load model and supporting files
model = joblib.load('model.pkl')
model_features = joblib.load('model_features.pkl')
le = joblib.load('label_encoder.pkl')

st.set_page_config(page_title='Student Burnout Risk Predictor', page_icon='🎓')
st.title('🎓 Student Academic Impact Predictor')
st.write('Predict whether social media usage habits are likely to affect academic performance.')

st.header('Enter Student Information')

age = st.slider('Age', 15, 30, 21)
usage_hours = st.slider('Average Daily Social Media Usage (hours)', 0.0, 12.0, 4.0, 0.1)
sleep_hours = st.slider('Average Sleep Hours per Night', 3.0, 10.0, 7.0, 0.1)
overall_impact = st.selectbox('Self-Reported Overall Impact', ['Negative', 'Neutral', 'Positive'])
gender = st.selectbox('Gender', ['Male', 'Female', 'Other'])

if st.button('Predict'):
    # Build input row with same encoding as training
    input_dict = dict.fromkeys(model_features, 0)

    if 'Age' in input_dict: input_dict['Age'] = age
    if 'Avg_Daily_Usage_Hours' in input_dict: input_dict['Avg_Daily_Usage_Hours'] = usage_hours
    if 'Sleep_Hours_Per_Night' in input_dict: input_dict['Sleep_Hours_Per_Night'] = sleep_hours

    impact_col = f'Overall_Impact_{overall_impact}'
    if impact_col in input_dict: input_dict[impact_col] = 1

    gender_col = f'Gender_{gender}'
    if gender_col in input_dict: input_dict[gender_col] = 1

    X_input = pd.DataFrame([input_dict])[model_features]
    prediction = model.predict(X_input)[0]
    proba = model.predict_proba(X_input)[0]

    result = le.inverse_transform([prediction])[0]

    if result == 'Yes':
        st.error(f'⚠️ Prediction: Social media usage is LIKELY to affect academic performance.')
    else:
        st.success(f'✅ Prediction: Social media usage is UNLIKELY to affect academic performance.')

    st.write(f'Confidence: {max(proba)*100:.1f}%')
