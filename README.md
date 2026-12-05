# 💳 Bankkártyás Csalás Detektáló Rendszer (Credit Card Fraud Detector)

Ez egy gépi tanulás alapú webes alkalmazás, amely valós időben képes azonosítani a gyanús bankkártyás tranzakciókat. A modellt a jól ismert Kaggle Credit Card Fraud Detection adathalmazon tanítottam be (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), és a rendkívül kiegyensúlyozatlan adatok hatékony kezelése érdekében SMOTE (Synthetic Minority Over-sampling Technique) túlmintavételezési eljárással kombinált Random Forest osztályozót alkalmaz.

## 🚀 Élő Demó
Az alkalmazás élesítve van és kipróbálható a Streamlit Community Cloud segítségével:
https://ccf-app.streamlit.app/

---

## 📊 Projekt Háttere és Üzleti Értéke

A banki tranzakciók során a csalások aránya rendkívül alacsony (~0.17%). Egy naiv modell, amely mindenre azt mondja, hogy "biztonságos", 99.83%-os pontosságot (Accuracy) érne el, de teljesen használhatatlan lenne, mert egyetlen csalást sem venne észre.

A projekt során több modellt és adat-kiegyenlítési technikát hasonlítottunk össze a holdout (tartott) teszthalmazon:

| Modell és Módszer | Precision (Csalások pontossága) | Recall (Csalások érzékenysége) | F1-Score | Téves riasztások aránya |
| :--- | :---: | :---: | :---: | :---: |
| **Eredeti Random Forest** | **87%** | 75% | 0.81 | ~0.00% |
| **Alulmintavételezett RF** | 7% | **91%** | 0.12 | 3.00% |
| **SMOTE Random Forest** 👑 | **42%** | **91%** | **0.58** | **0.05%** |

### Miért a SMOTE + Random Forest a győztes?
* **Magas biztonság:** A csalások **91%-át** sikeresen megállítja (Recall).
* **Minimális ügyfél-bosszúság:** Az alulmintavételezéssel szemben (ahol rengeteg ártatlan tranzakciót zároltunk volna hibásan a 7%-os precízió miatt), a **SMOTE 42%-os precíziót** biztosít. Ez azt jelenti, hogy az indokolatlan kártyaletiltások száma elenyésző, miközben a biztonság maximális.

---

## 🛠️ Alkalmazás Funkciói

1. **Kézi Tranzakció Tesztelés:** A csúszkák segítségével megadhatod a tranzakció összegét, idejét, valamint finomhangolhatod az anonimizált PCA (V1-V10) értékeket, a modell pedig azonnal kiírja a csalás valószínűségét.
2. **Csoportos Tesztelés (Batch Test):** Feltölthetsz egy tranzakciókat tartalmazó CSV fájlt (pl. a mellékelt `test_samples.csv` fájlt), és a rendszer egyszerre kiértékeli az összes sort, megjelenítve a modell pontosságát.

---

## 📦 Helyi Futtatás (Local Setup)

Ha szeretnéd a saját számítógépeden futtatni a projektet, kövesd az alábbi lépéseket:

### 1. Repozitórium klónozása
```bash
git clone https://github.com/Fejetlen/Machine-Learning-Practice-Credit-Card-Fraud-Detection-Dataset-.git
cd Machine-Learning-Practice-Credit-Card-Fraud-Detection-Dataset-
```

### 2. Szükséges csomagok telepítése
Javasolt egy virtuális környezet (venv) használata:
```bash
python -m venv venv
source venv/bin/activate  # Windows esetén: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Alkalmazás futtatása
```bash
streamlit run app.py
```

---

## 📂 Repozitórium Szerkezete

* `app.py`: A Streamlit webes alkalmazás forráskódja.
* `model_pack.pkl`: A szerializált Random Forest modell és a RobustScaler skálázó objektum.
* `requirements.txt`: A futtatáshoz szükséges Python könyvtárak listája.
* `README.md`: Ez a leírás.
* `creditcard.csv`: Az eredeti adathalmaz kaggle-ről.
* `test_samples.csv`: Példa fájl a csoportos tesztelés kipróbálásához.

## Colab link
https://colab.research.google.com/drive/1Jr-ivQBEI5fMHsH4ChUwQPf7CodC_tyg
