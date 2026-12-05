"""Praktikum 12: penggunaan perangkat lunak data mining pada dataset Titanic.

Menjalankan Bagian 4.1 sampai 4.7 modul, ditambah percobaan Tugas 1 dan
perbandingan cross-validation pada seluruh 891 baris. Semua keluaran dicetak
dengan penanda [OUTPUT x.y] supaya bisa dipotong menjadi tangkapan layar.
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
                             classification_report, precision_score,
                             recall_score, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.width", 118)
pd.set_option("display.max_columns", 40)

AKAR = Path(__file__).resolve().parents[1]
DUMP = AKAR / "data"
LOG = AKAR / "hasil"
GAMBAR = AKAR / "gambar"
LOG.mkdir(parents=True, exist_ok=True)
GAMBAR.mkdir(parents=True, exist_ok=True)

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"


def cetak(judul, teks=""):
    print(f"\n[OUTPUT {judul}]")
    if teks:
        print(teks)


def simpan_gambar(fig, nama):
    w, h = fig.get_size_inches()
    if w / h < 1.9:
        fig.set_size_inches(8.6, 8.6 / 1.9)
    fig.savefig(GAMBAR / nama, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- 4.1 memuat data
try:
    df = pd.read_csv(URL)
    sumber = "repositori seaborn (mwaskom/seaborn-data)"
except Exception:  # jaringan lambat: pakai salinan lokal di dump/
    df = pd.read_csv(DUMP / "titanic.csv")
    sumber = "salinan lokal dump/titanic.csv"

cetak("4.1")
print("Bentuk data :", df.shape)
print("Nilai hilang per kolom:")
print(df.isna().sum()[lambda s: s > 0].to_string())
print("Sebaran label survived:")
print(df["survived"].value_counts().sort_index().to_string())

kolom = list(df.columns)
cetak("4.1b")
print("Kolom:", ", ".join(kolom))
print("Jumlah kolom:", len(kolom))

# ------------------------------------------------------- 4.2 memilih atribut
num = ["age", "sibsp", "parch", "fare"]
cat = ["pclass", "sex", "embarked"]
X = df[num + cat]
y = df["survived"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
cetak("4.2")
print(f"Data latih: {len(X_tr)}, data uji: {len(X_te)}")
print("Atribut numerik :", num)
print("Atribut kategorikal:", cat)

# --------------------------------------------------- 4.3 ColumnTransformer
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), cat)])
Xt = prep.fit_transform(X_tr)
cetak("4.3")
print("Bentuk hasil pra-pemrosesan:", Xt.shape)
print("Kolom hasil transformasi:")
print("\n".join(prep.get_feature_names_out()))

# ------------------------------------------------- 4.4 tiga algoritma, CV 10
models = {"Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
          "Naive Bayes": GaussianNB(),
          "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5)}
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
rows, detail_cv = [], {}
for nama, m in models.items():
    pipe = Pipeline([("prep", prep), ("model", m)])
    s = cross_validate(pipe, X_tr, y_tr, cv=cv,
                       scoring=["accuracy", "precision", "recall", "f1"])
    detail_cv[nama] = {k[5:]: [round(float(s[k].mean()), 4), round(float(s[k].std()), 4)]
                       for k in s if k.startswith("test_")}
    rows.append({"Model": nama,
                 **{k[5:]: f"{s[k].mean():.3f} +/- {s[k].std():.3f}"
                    for k in s if k.startswith("test_")}})
tabel_cv = pd.DataFrame(rows)
cetak("4.4")
print(tabel_cv.to_string(index=False))

# --------------------------------------------- 4.5 model akhir + data uji
final = Pipeline([("prep", prep),
                  ("model", DecisionTreeClassifier(max_depth=4, random_state=42))])
final.fit(X_tr, y_tr)
pred = final.predict(X_te)
cm = confusion_matrix(y_te, pred)
cetak("4.5")
print("Confusion matrix data uji:")
print(cm)
print(classification_report(y_te, pred, target_names=["tidak selamat", "selamat"],
                            digits=3))

fig, ax = plt.subplots(figsize=(5.4, 4.4))
ConfusionMatrixDisplay(cm, display_labels=["Tidak selamat", "Selamat"]).plot(
    ax=ax, cmap="Greys", colorbar=False, values_format="d")
ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
ax.set_title("Decision Tree depth 4 pada 179 data uji", fontsize=11)
simpan_gambar(fig, "12_cm_dt.png")

# ------------------------------------------------- 4.6 simpan dan pakai ulang
joblib.dump(final, AKAR / "hasil" / "model_titanic_dt.joblib")
model = joblib.load(AKAR / "hasil" / "model_titanic_dt.joblib")
baru = pd.DataFrame([
    {"age": 28, "sibsp": 0, "parch": 0, "fare": 8.05, "pclass": 3,
     "sex": "male", "embarked": "S"},
    {"age": 30, "sibsp": 1, "parch": 1, "fare": 80.0, "pclass": 1,
     "sex": "female", "embarked": np.nan}])
cetak("4.6")
print("Prediksi    :", model.predict(baru))
print("Peluang     :", np.round(model.predict_proba(baru), 3))
print("Ukuran berkas model:", (AKAR / "hasil" / "model_titanic_dt.joblib").stat().st_size,
      "byte")

# ------------------------------------------------ 4.7 eksperimen kebocoran data
Xl = df[num + cat + ["alive"]]
Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(
    Xl, y, test_size=0.2, random_state=42, stratify=y)
prep_l = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), cat + ["alive"])])
leak = Pipeline([("prep", prep_l),
                 ("model", DecisionTreeClassifier(max_depth=4, random_state=42))])
leak.fit(Xl_tr, yl_tr)
akurasi_leak = leak.score(Xl_te, yl_te)
cetak("4.7")
print("Akurasi uji tanpa kolom alive:", round(final.score(X_te, y_te), 4))
print("Akurasi uji dengan kolom alive:", round(float(akurasi_leak), 4))
print("Contoh 5 baris kolom alive vs survived:")
print(df[["alive", "survived"]].drop_duplicates().to_string(index=False))

fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.bar(["Tanpa kolom alive", "Dengan kolom alive"],
       [final.score(X_te, y_te), akurasi_leak], color=["#bdbdbd", "#444444"], width=0.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Akurasi data uji")
ax.set_title("Akurasi melonjak sempurna saat label ditulis ulang sebagai atribut", fontsize=10)
for i, v in enumerate([final.score(X_te, y_te), akurasi_leak]):
    ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
simpan_gambar(fig, "12_kebocoran.png")

# ------------------------------- Tugas 1: menaikkan recall kelas selamat
percobaan = []
def uji(nama, pipe, catatan):
    pipe.fit(X_tr, y_tr)
    p = pipe.predict(X_te)
    tn, fp, fn, tp = confusion_matrix(y_te, p).ravel()
    percobaan.append({"percobaan": nama, "catatan": catatan,
                      "akurasi": round(float((tp + tn) / len(y_te)), 4),
                      "precision": round(float(precision_score(y_te, p)), 4),
                      "recall": round(float(recall_score(y_te, p)), 4),
                      "f1": round(float(f1_score(y_te, p)), 4),
                      "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)})

uji("Decision Tree depth 4", Pipeline([("prep", prep),
    ("model", DecisionTreeClassifier(max_depth=4, random_state=42))]),
    "pengaturan dasar modul")
uji("Depth 4 + class_weight balanced", Pipeline([("prep", prep),
    ("model", DecisionTreeClassifier(max_depth=4, class_weight="balanced",
                                     random_state=42))]),
    "bobot kelas menyeimbangkan 549 dan 342")
uji("Depth 6 + class_weight balanced", Pipeline([("prep", prep),
    ("model", DecisionTreeClassifier(max_depth=6, class_weight="balanced",
                                     random_state=42))]),
    "pohon lebih dalam, risiko overfitting")

# ambang dari prediksi probabilitas
final_bal = Pipeline([("prep", prep),
    ("model", DecisionTreeClassifier(max_depth=4, class_weight="balanced",
                                     random_state=42))]).fit(X_tr, y_tr)
prob = final_bal.predict_proba(X_te)[:, 1]
for amb in (0.35, 0.40, 0.50):
    p = (prob >= amb).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, p).ravel()
    percobaan.append({"percobaan": f"Ambang {amb:.2f}", "catatan": "ambang probabilitas",
                      "akurasi": round(float((tp + tn) / len(y_te)), 4),
                      "precision": round(float(precision_score(y_te, p)), 4),
                      "recall": round(float(recall_score(y_te, p)), 4),
                      "f1": round(float(f1_score(y_te, p)), 4),
                      "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)})
tabel_percobaan = pd.DataFrame(percobaan)
cetak("T1")
print(tabel_percobaan[["percobaan", "akurasi", "precision", "recall", "f1"]]
      .to_string(index=False))

fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(len(tabel_percobaan))
ax.bar(x - 0.19, tabel_percobaan["precision"], width=0.38, color="#bdbdbd",
       label="Presisi")
ax.bar(x + 0.19, tabel_percobaan["recall"], width=0.38, color="#444444",
       label="Recall")
ax.set_xticks(x)
ax.set_xticklabels(["DT d4", "d4 balanced", "d6 balanced", "ambang 0,35",
                    "ambang 0,40", "ambang 0,50"], fontsize=8, rotation=15)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Nilai")
ax.legend(fontsize=9, frameon=False)
ax.set_title("Presisi dan recall kelas selamat pada enam pengaturan", fontsize=10)
simpan_gambar(fig, "12_percobaan_recall.png")

# --------------------- Tugas 2: cross-validation pada seluruh 891 baris
rows_all = []
for nama, m in models.items():
    pipe = Pipeline([("prep", prep), ("model", m)])
    s = cross_validate(pipe, X, y, cv=cv,
                       scoring=["accuracy", "precision", "recall", "f1"])
    rows_all.append({"Model": nama,
                     **{k[5:]: f"{s[k].mean():.3f} +/- {s[k].std():.3f}"
                        for k in s if k.startswith("test_")}})
tabel_all = pd.DataFrame(rows_all)
cetak("T2")
print("10-fold cross-validation pada seluruh 891 baris")
print(tabel_all.to_string(index=False))

# ---------------------------------------------------------------- ringkasan JSON
ringkasan = {
    "sumber_data": sumber,
    "bentuk_data": list(df.shape),
    "jumlah_kolom": len(kolom),
    "nilai_hilang": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
    "sebaran_label": {str(k): int(v) for k, v in df["survived"].value_counts().sort_index().items()},
    "pembagian": {"latih": int(len(X_tr)), "uji": int(len(X_te))},
    "bentuk_transformasi": [int(Xt.shape[0]), int(Xt.shape[1])],
    "cv_latih": detail_cv,
    "tabel_cv_latih": tabel_cv.to_dict("records"),
    "confusion_matrix_uji": cm.tolist(),
    "akurasi_uji": round(float(final.score(X_te, y_te)), 4),
    "akurasi_tanpa_alive": round(float(final.score(X_te, y_te)), 4),
    "akurasi_dengan_alive": round(float(akurasi_leak), 4),
    "prediksi_contoh": {"label": [int(v) for v in model.predict(baru)],
                        "peluang": np.round(model.predict_proba(baru), 3).tolist()},
    "percobaan_recall": percobaan,
    "cv_semua_data": tabel_all.to_dict("records"),
    "versi": {"pandas": pd.__version__, "numpy": np.__version__,
              "sklearn": __import__("sklearn").__version__,
              "python": __import__("sys").version.split()[0]},
}
(AKAR / "hasil" / "hasil_12.json").write_text(
    json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8")

# tabel pengelompokan 15 kolom Titanic (Tugas 4)
kelompok = [
    ("survived", "label", "label yang diprediksi, tidak dipakai sebagai atribut"),
    ("pclass", "layak", "kelas tiket, tersedia sebelum kejadian"),
    ("sex", "layak", "jenis kelamin, tersedia sebelum kejadian"),
    ("age", "layak", "usia, 177 nilai hilang diisi median"),
    ("sibsp", "layak", "jumlah saudara atau pasangan"),
    ("parch", "layak", "jumlah orang tua atau anak"),
    ("fare", "layak", "harga tiket"),
    ("embarked", "layak", "pelabuhan keberangkatan, 2 nilai hilang"),
    ("class", "duplikat", "salinan pclass dalam bentuk teks"),
    ("who", "duplikat", "turunan sex dan age"),
    ("adult_male", "duplikat", "turunan sex dan age"),
    ("deck", "hilang", "688 dari 891 kosong, 77 persen"),
    ("embark_town", "duplikat", "salinan embarked"),
    ("alive", "bocor", "label survived ditulis ulang sebagai teks"),
    ("alone", "duplikat", "turunan sibsp dan parch"),
]
pd.DataFrame(kelompok, columns=["kolom", "kelompok", "alasan"]).to_csv(
    AKAR / "hasil" / "kelompok_kolom_titanic.csv", index=False)
cetak("T4")
print(pd.DataFrame(kelompok, columns=["kolom", "kelompok", "alasan"]).to_string(index=False))
print("\n[OUTPUT selesai]")
