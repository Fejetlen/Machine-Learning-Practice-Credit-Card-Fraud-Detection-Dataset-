import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.set_page_config(page_title="Credit Card Fraud Detector", layout="centered")

st.title("💳 Bankkártyás Csalás Detektáló")
st.write("Ez a demó a SMOTE + Random Forest modellel készült a csalások valós idejű kiszűrésére.")

# Modell betöltése
@st.cache_resource
def load_model():
    with open('model_pack.pkl', 'rb') as f:
        return pickle.load(f)

try:
    pack = load_model()
    model = pack['model']
    scaler = pack['scaler']
except Exception as e:
    st.error(f"Hiba a modell betöltésekor: {e}")
    st.info("Győződj meg róla, hogy a 'model_pack.pkl' fájl a GitHub repódban van az app.py mellett!")
    st.stop()

# UI paraméterek megadása
st.header("Tranzakció Paraméterek")

amount_raw = st.number_input("Tranzakció összege (€)", min_value=0.0, value=25.0, step=1.0)
time_raw = st.slider("Időpont (0-1 normalizált skálán)", min_value=0.0, max_value=1.0, value=0.5)

st.write("Mivel az adatok anonimizáltak, a V1-V28 PCA komponenseket véletlenszerűen generáljuk a teszteléshez, de tetszés szerint módosíthatod őket.")

# Alapértelmezett PCA értékek (0 körüli értékek)
pca_values = {}
for i in range(1, 29):
    pca_values[f'V{i}'] = st.sidebar.slider(f'V{i} érték', -5.0, 5.0, 0.0, step=0.1)

if st.button("Tranzakció Ellenőrzése", type="primary"):
    # Amount skálázása a mentett scalerrel
    scaled_amount = scaler.transform(np.array([[amount_raw]]))[0][0]
    
    # Input vektor összeállítása (Time, V1-V28, Amount)
    input_features = [time_raw]
    for i in range(1, 29):
        input_features.append(pca_values[f'V{i}'])
    input_features.append(scaled_amount)
    
    input_array = np.array([input_features])
    
    # Predikció
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]
    
    # Eredmény kijelzése
    st.subheader("Eredmény:")
    if prediction == 1:
        st.error(f"🚨 GYANÚS TRANZAKCIÓ! (Csalás valószínűsége: {probability:.2%})")
        st.warning("Javasolt lépés: A kártya ideiglenes zárolása és az ügyfél értesítése.")
    else:
        st.success(f"✅ Biztonságos tranzakció. (Csalás valószínűsége: {probability:.2%})")
