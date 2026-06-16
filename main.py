import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("mushroom.csv", sep=";")

print("Quantidade de registros:", len(df))
print("Quantidade de colunas:", len(df.columns))

print("\nValores '?' em stalk-root:")
print((df["stalk-root"] == "?").sum())

# Substitui ? por NaN
df["stalk-root"] = df["stalk-root"].replace("?", np.nan)

# Preenche pela moda
df["stalk-root"] = df["stalk-root"].fillna(
    df["stalk-root"].mode()[0]
)

encoders = {}

for coluna in df.columns:
    le = LabelEncoder()
    df[coluna] = le.fit_transform(df[coluna])
    encoders[coluna] = le


X = df.drop("mushroom_type", axis=1)
y = df["mushroom_type"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


modelo = DecisionTreeClassifier(
    random_state=42
)

modelo.fit(X_train, y_train)


y_pred = modelo.predict(X_test)


acc = accuracy_score(y_test, y_pred)

print("\n==============================")
print("RESULTADOS")
print("==============================")

print(f"\nAcurácia: {acc*100:.2f}%")

print("\nMatriz de Confusão:")
print(confusion_matrix(y_test, y_pred))

print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred))


amostra = X_test.iloc[[0]]

resultado = modelo.predict(amostra)[0]

classe_prevista = encoders["mushroom_type"].inverse_transform(
    [resultado]
)[0]

classe_real = encoders["mushroom_type"].inverse_transform(
    [y_test.iloc[0]]
)[0]

print("\n==============================")
print("EXEMPLO DE PREVISÃO")
print("==============================")

print(
    "Previsto:",
    "COMESTÍVEL" if classe_prevista == "e" else "VENENOSO"
)

print(
    "Real:     ",
    "COMESTÍVEL" if classe_real == "e" else "VENENOSO"
)