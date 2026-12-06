# Proses RapidMiner AI Studio

Berkas `proses_titanic.rmp` dibuka di RapidMiner AI Studio 2609 (edisi Educational) dan dijalankan
pada `data/titanic_weka.csv`.

Susunan proses: Read CSV, Set Role, Split Data 70/30 bertingkat (seed 42), Replace Missing Values,
Decision Tree kedalaman 4, Apply Model, Performance.

Imputasi berada di cabang pelatihan, sehingga nilai pengisi hanya dipelajari dari 70 persen data.

Hasil yang terbaca di panel Results:

| Metrik | Nilai |
|---|---|
| Accuracy | 78,19 persen |
| Precision kelas ya | 97,87 persen |
| Recall kelas ya | 46,00 persen |
| F-measure kelas ya | 62,16 persen |
| Class recall tidak / ya | 99,39 persen / 46,00 persen |
| Class precision tidak / ya | 74,89 persen / 97,87 persen |

Confusion matrix (baris prediksi, kolom nilai sebenarnya): prediksi tidak 164 dan 55, prediksi ya 1
dan 46.

Operator Cross Validation bawaan tidak tersedia pada edisi ini, sehingga pembagian data memakai
Split Data. Angkanya karena itu tidak sepenuhnya setara dengan Python dan Weka yang memakai 10-fold
cross-validation.
