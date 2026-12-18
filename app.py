import streamlit as st
import pandas as pd
import numpy as np
import joblib

saved = joblib.load('trained_models.joblib')
models = saved['models']
encoder = saved['encoder']
columns = saved['columns']

st.title('Crop Recommendation System')
st.write('Four machine learning models and RFXG ensemble')
choice = st.selectbox('Select model', list(models) + ['RFXG Soft Voting'])
values = []
for column in columns:
    values.append(st.number_input(column, value=0.0, format='%.2f'))

if st.button('Predict Crop'):
    if not 0 <= values[5] <= 14 or not 0 <= values[4] <= 100 or any(values[i] < 0 for i in [0, 1, 2, 6]):
        st.error('Check pH (0-14), humidity (0-100), nutrients and rainfall (nonnegative).')
    else:
        row = pd.DataFrame([values], columns=columns)
        if choice == 'RFXG Soft Voting':
            p1 = models['Random Forest'].predict_proba(row)
            p2 = models['XGBoost'].predict_proba(row)
            prediction = np.argmax((p1 + p2) / 2, axis=1)[0]
        else:
            prediction = models[choice].predict(row)[0]
        crop = encoder.inverse_transform([int(prediction)])[0]
        st.success('Recommended Crop: ' + crop.title())
st.caption('Educational prediction, not a guarantee of crop yield.')
