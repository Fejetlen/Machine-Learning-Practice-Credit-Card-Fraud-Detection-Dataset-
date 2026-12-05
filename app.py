import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.set_page_config(page_title="Credit Card Fraud Detector", layout="wide")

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

tab1, tab2 = st.tabs(["Single Transaction Test (Kézi bevitel)", "Batch Test (CSV fájl feltöltése)"])

with tab1:
    st.header("Egyedi Tranzakció Ellenőrzése")
    col1, col2 = st.columns(2)
    
    with col1:
        amount_raw = st.number_input("Tranzakció összege (€)", min_value=0.0, value=25.0, step=1.0, key="single_amount")
        time_raw = st.slider("Időpont (0-1 normalizált skálán)", min_value=0.0, max_value=1.0, value=0.5, key="single_time")
    
    with col2:
        st.write("PCA komponensek finomhangolása (alapértelmezett: 0)")
        pca_values = {}
        for i in range(1, 11): # Az első 10-et kirakjuk a főoldalra a többit a háttérben nullán tartjuk az egyszerűségért
            pca_values[f'V{i}'] = st.slider(f'V{i} érték', -5.0, 5.0, 0.0, step=0.1, key=f"single_v{i}")
        for i in range(11, 29):
            pca_values[f'V{i}'] = 0.0

    if st.button("Ellenőrzés", type="primary"):
        scaled_amount = scaler.transform(np.array([[amount_raw]]))[0][0]
        input_features = [time_raw]
        for i in range(1, 29):
            input_features.append(pca_values[f'V{i}'])
        input_features.append(scaled_amount)
        
        input_array = np.array([input_features])
        prediction = model.predict(input_array)[0]
        probability = model.predict_proba(input_array)[0][1]
        
        st.subheader("Eredmény:")
        if prediction == 1:
            st.error(f"🚨 GYANÚS TRANZAKCIÓ! (Csalás valószínűsége: {probability:.2%})")
        else:
            st.success(f"✅ Biztonságos tranzakció. (Csalás valószínűsége: {probability:.2%})")

with tab2:
    st.header("Csoportos Tesztelés CSV feltöltésével")
    st.write("Töltsd fel a `test_samples.csv` fájlt, és a modellünk azonnal kiértékeli az összes sort!")
    
    uploaded_file = st.file_uploader("Válassz ki egy CSV fájlt", type="csv")
    
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            
            # Ha benne van a Class oszlop (ground truth), elmentjük és levágjuk a predikcióhoz
            true_labels = None
            if 'Class' in input_df.columns:
                true_labels = input_df['Class'].astype(int)
                predict_df = input_df.drop(columns=['Class'])
            else:
                predict_df = input_df.copy()
                
            # Skálázzuk az Amount oszlopot a mentett scalerrel
            scaled_amounts = scaler.transform(predict_df[['Amount']].to_numpy())
            features_to_predict = predict_df.copy()
            features_to_predict['Amount'] = scaled_amounts
            
            # Predikció futtatása
            predictions = model.predict(features_to_predict.to_numpy())
            probabilities = model.predict_proba(features_to_predict.to_numpy())[:, 1]
            
            # Eredmények összerakása
            results_df = pd.DataFrame({
                'Idő (Time)': input_df['Time'],
                'Összeg (€)': input_df['Amount'],
                'Modell Tipp': ['🚨 Csalás' if p == 1 else '✅ Rendben' for p in predictions],
                'Csalási Valószínűség': [f"{prob:.2%}" for prob in probabilities]
            })
            
            if true_labels is not None:
                results_df['Valóság (Eredeti oszlop)'] = ['🚨 Csalás' if t == 1 else '✅ Rendben' for t in true_labels]
                # Pontosság kiszámítása
                correct = (predictions == true_labels).sum()
                st.metric(label="Modell Pontossága ezen a tesztfájlon", value=f"{correct}/{len(input_df)} ({correct/len(input_df):.1%})")
            
            st.dataframe(results_df, use_container_width=True)
            
        except Exception as e:
            st.error(f"Hiba történt a fájl feldolgozása közben: {e}")
