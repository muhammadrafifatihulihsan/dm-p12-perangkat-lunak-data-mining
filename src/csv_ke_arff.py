"""Mengubah titanic_weka.csv menjadi ARFF lalu menjalankan tiga algoritma di Weka.

Dipakai lewat berkas batch supaya keluaran konsol Weka tersimpan apa adanya.
"""

import csv
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
SUMBER = AKAR / "data" / "titanic_weka.csv"
TUJUAN = AKAR / "data" / "titanic_weka.arff"

with SUMBER.open(encoding="utf-8", newline="") as f:
    baris = list(csv.reader(f))

kepala, isi = baris[0], baris[1:]
atribut = []
for j, nama in enumerate(kepala):
    nilai = sorted({b[j] for b in isi if b[j] not in ("?", "")})
    numerik = all(nilai_v.replace(".", "").replace("-", "").isdigit() and nilai_v != ""
                  for nilai_v in nilai)
    if nama == "survived":
        atribut.append(f"@attribute {nama} {{{','.join(nilai)}}}")
    elif numerik and nama in ("age", "sibsp", "parch", "fare"):
        atribut.append(f"@attribute {nama} numeric")
    else:
        atribut.append(f"@attribute {nama} {{{','.join(nilai)}}}")

with TUJUAN.open("w", encoding="utf-8", newline="\n") as f:
    f.write("@relation titanic\n\n")
    f.write("\n".join(atribut))
    f.write("\n\n@data\n")
    for b in isi:
        f.write(",".join(b))
        f.write("\n")

print(TUJUAN, len(isi), "baris")
print("\n".join(atribut))
