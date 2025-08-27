#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bike Sharing (UCI) – Análisis descriptivo y validación básica (day.csv)
Autor: (pon tu nombre)
Descripción:
  - Carga day.csv del Bike Sharing Dataset (UCI)
  - Limpieza rápida (tipos, NA), EDA con gráficos y correlaciones
  - División temporal (2011 = train, 2012 = valid)
  - Modelos base: Regresión Lineal y Random Forest
  - Métricas: RMSE, MAE, R2
Uso:
  1) Descarga y coloca 'day.csv' en la misma carpeta de este script.
  2) Ejecuta:  python bike_sharing_workflow.py
Salidas:
  - Carpeta 'figures/' con PNGs de las gráficas
  - Métricas impresas en consola
Notas:
  - No usamos 'casual' ni 'registered' para evitar fuga de información (leakage),
    pues cnt = casual + registered.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------- Configuración ----------
DATA_FILE = 'day.csv'  # Coloca aquí la ruta a tu day.csv si está en otra ubicación
OUT_DIR = Path('figures')
OUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# ---------- Funciones auxiliares ----------
def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

def print_metrics(y_true, y_pred, etiqueta=''):
    print(f'== {etiqueta} ==')
    print(f'  R2   : {r2_score(y_true, y_pred):.4f}')
    print(f'  RMSE : {rmse(y_true, y_pred):.2f}')
    print(f'  MAE  : {mean_absolute_error(y_true, y_pred):.2f}')
    print()

# ---------- 1) Carga de datos ----------
if not Path(DATA_FILE).exists():
    raise FileNotFoundError(f"No se encontró '{DATA_FILE}'. Coloca 'day.csv' junto a este script.")

df = pd.read_csv(DATA_FILE)

# ---------- 2) Tipos y limpieza mínima ----------
if 'dteday' in df.columns:
    df['dteday'] = pd.to_datetime(df['dteday'])

cat_cols = ['season','yr','mnth','holiday','weekday','workingday','weathersit']
for c in cat_cols:
    if c in df.columns:
        df[c] = df[c].astype('category')

# Comprobación de NA
na_counts = df.isna().sum()
print("Valores perdidos por columna:\n", na_counts[na_counts>0].sort_values(ascending=False))
if na_counts.sum() == 0:
    print("No se detectaron valores perdidos.\n")

# ---------- 3) EDA básica ----------
print("\nDescripción numérica:\n", df.describe())

# Histograma de cnt
plt.figure()
df['cnt'].hist(bins=30)
plt.title('Distribución de cnt (alquileres diarios)')
plt.xlabel('cnt')
plt.ylabel('Frecuencia')
plt.tight_layout()
plt.savefig(OUT_DIR / 'hist_cnt.png', dpi=150)

# Evolución temporal
plt.figure()
plt.plot(df['dteday'], df['cnt'])
plt.title('Evolución temporal de cnt')
plt.xlabel('Fecha')
plt.ylabel('cnt')
plt.tight_layout()
plt.savefig(OUT_DIR / 'cnt_time_series.png', dpi=150)

# Boxplots
for c in ['season','mnth','weekday','weathersit','workingday','holiday','yr']:
    if c in df.columns:
        plt.figure()
        sns.boxplot(x=c, y='cnt', data=df)
        plt.title(f'cnt por {c}')
        plt.tight_layout()
        plt.savefig(OUT_DIR / f'box_cnt_by_{c}.png', dpi=150)

# Relación meteorológica
for col in ['temp','atemp','hum','windspeed']:
    if col in df.columns:
        plt.figure()
        sns.scatterplot(x=col, y='cnt', data=df, alpha=0.6)
        sns.regplot(x=col, y='cnt', data=df, scatter=False, ci=None)
        plt.title(f'cnt vs {col}')
        plt.tight_layout()
        plt.savefig(OUT_DIR / f'scatter_cnt_{col}.png', dpi=150)

# Correlación
num_cols = ['temp','atemp','hum','windspeed','cnt']
corr = df[num_cols].corr()
plt.figure()
sns.heatmap(corr, annot=True, fmt='.2f', square=True)
plt.title('Matriz de correlación (numéricas)')
plt.tight_layout()
plt.savefig(OUT_DIR / 'corr_matrix.png', dpi=150)

# ---------- 4) División modelización/validación ----------
train = df[df['yr'] == 0].copy()
valid = df[df['yr'] == 1].copy()

target = 'cnt'
drop_leakage = ['casual','registered','cnt','dteday','instant']
feature_cols = [c for c in df.columns if c not in drop_leakage]
X_train = train[feature_cols]
y_train = train[target]
X_valid = valid[feature_cols]
y_valid = valid[target]

cat_features = [c for c in cat_cols if c in X_train.columns]
num_features = [c for c in ['temp','atemp','hum','windspeed'] if c in X_train.columns]

preprocess = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', drop=None), cat_features),
        ('num', StandardScaler(), num_features),
    ],
    remainder='drop'
)

# ---------- 5) Modelos ----------
models = {
    'LinearRegression': LinearRegression(),
    'RandomForest': RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    )
}

for name, model in models.items():
    pipe = Pipeline(steps=[('prep', preprocess), ('model', model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_valid)
    print_metrics(y_valid, preds, etiqueta=name)

print("Gráficas guardadas en:", OUT_DIR.resolve())
print("Fin del flujo de trabajo.")
