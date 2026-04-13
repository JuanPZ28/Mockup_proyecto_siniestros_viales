from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import re
import os
import pickle
import unicodedata

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

app = Flask(__name__)


def limpiar_texto(texto):
    texto = unicodedata.normalize('NFKD', texto)
    texto = texto.encode('ascii', 'ignore').decode('utf-8')
    return texto.replace(" ", "").replace("/", "").replace("-", "").replace("(", "").replace(")", "").replace(":", "")



def entrenar_y_guardar_modelo():

    BASE_DIR = os.path.dirname(__file__)
    path = os.path.join(BASE_DIR, "Road_Accidents_OneHot.csv")

    df = pd.read_csv(path, sep=';')

    # TARGET REAL (SIN TRAMPA)
    y = df['Casualty Severity_Serious']

    # eliminar TODAS las columnas de severidad
    columnas_a_eliminar = [
        'Casualty Severity_Slight',
        'Casualty Severity_Serious'
    ]

    for col in ['mi_spread', 'puntos_sev', 'averagespread']:
        if col in df.columns:
            columnas_a_eliminar.append(col)

    X = df.drop(columns=columnas_a_eliminar)

    # limpiar nombres
    X.columns = [limpiar_texto(col) for col in X.columns]

    columnas_modelo = X.columns.tolist()

    model = XGBClassifier(random_state=42, eval_metric='logloss')

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("Entrenando modelo...")

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        print("ACC:", accuracy_score(y_test, pred))
        print("AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

    # entrenamiento final
    model.fit(X, y)

    # guardar modelo
    with open(os.path.join(BASE_DIR, "modelo_xgb.pkl"), "wb") as f:
        pickle.dump(model, f)

    # guardar columnas
    with open(os.path.join(BASE_DIR, "columnas_modelo.pkl"), "wb") as f:
        pickle.dump(columnas_modelo, f)

    print("Modelo guardado correctamente ")


# entrenar solo si no existe
if not os.path.exists("modelo_xgb.pkl"):
    entrenar_y_guardar_modelo()

# CARGA
def cargar_modelo_y_columnas():
    BASE_DIR = os.path.dirname(__file__)

    with open(os.path.join(BASE_DIR, "modelo_xgb.pkl"), "rb") as f:
        model = pickle.load(f)

    with open(os.path.join(BASE_DIR, "columnas_modelo.pkl"), "rb") as f:
        columnas = pickle.load(f)

    return model, columnas


model, columnas_modelo = cargar_modelo_y_columnas()

# PREDICCIÓN
def predecir_usuario(form):

    data = {col: 0 for col in columnas_modelo}

    # numéricas
    data["NumberofVehicles"] = int(form["num_vehicles"])
    data["Time24hr"] = int(form["time_24"])
    data["AgeofCasualty"] = int(form["age"])

    # categóricas
    mapping = {
        "RoadSurface": form["road_surface"],
        "LightingConditions": form["lighting"],
        "WeatherConditions": form["weather"],
        "CasualtyClass": form["casualty_class"],
        "SexofCasualty": form["sex"],
        "TypeofVehicle": form["vehicle_type"]
    }

    for prefix, value in mapping.items():
        col = f"{prefix}_{limpiar_texto(value)}"
        if col in data:
            data[col] = 1

    df = pd.DataFrame([data])
    df = df[columnas_modelo]

    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return pred, prob

# RUTAS
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    pred, prob = predecir_usuario(request.form)

    resultado = "Alta probabilidad de accidente grave" if pred == 1 else "Baja probabilidad de accidente grave"

    return render_template(
        "resultado.html",
        resultado=resultado,
        probabilidad=round(prob * 100, 2)
    )

# RUN
if __name__ == '__main__':
    app.run(debug=True)