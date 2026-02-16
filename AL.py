# Installer les librairies si besoin
# pip install pandas scikit-learn tensorflow tensorflowjs openpyxl

import pandas as pd
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
import tensorflowjs as tfjs

# ----------------------------
# 1. Charger les emails
# ----------------------------
df = pd.read_excel("emails_database.xlsx")  # ou ton fichier 5000 lignes
df["text"] = df["Sujet"] + " " + df["Corps du message"]
df["labels_list"] = df["Labels"].apply(lambda x: [l.strip() for l in x.split(",")])

# ----------------------------
# 2. Multi-label binarisation
# ----------------------------
mlb = MultiLabelBinarizer()
y = mlb.fit_transform(df["labels_list"])
labels = list(mlb.classes_)

# ----------------------------
# 3. TF-IDF vectorisation
# ----------------------------
vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
X = vectorizer.fit_transform(df["text"]).toarray()

# ----------------------------
# 4. Entraîner petit réseau dense
# ----------------------------
model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(len(labels), activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer=Adam(1e-3), metrics=['accuracy'])
model.fit(X, y, epochs=2, batch_size=16, validation_split=0.1)

# ----------------------------
# 5. Exporter le modèle TF.js
# ----------------------------
model.save("emails_model.keras")
tfjs.converters.save_keras_model(model, "./emails_model_tfjs")

# ----------------------------
# 6. Exporter vocabulaire et labels JSON
# ----------------------------
# Convertir numpy.int64 en int natif
vocab_dict_clean = {k:int(v) for k,v in vectorizer.vocabulary_.items()}

# Sauvegarder en JSON
with open("tfidf_vocab.json", "w", encoding="utf-8") as f:
    import json
    json.dump(vocab_dict_clean, f, ensure_ascii=False)

# Sauvegarder labels
with open("labels.json", "w", encoding="utf-8") as f:
    json.dump(list(labels), f, ensure_ascii=False)

print("Vocabulaire et labels exportés correctement !")


print("Export terminé !")
