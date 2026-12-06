# Perangkat Lunak Data Mining pada Kasus Titanic

Perbandingan alur data mining yang sama di scikit-learn dan Weka pada data 891 penumpang RMS Titanic, ditambah eksperimen kebocoran data untuk menunjukkan akibat memakai atribut yang sebenarnya salinan label.

## Ringkasan hasil

Pada 712 data latih dengan 10-fold cross-validation, akurasi ketiga algoritma hampir sama, yaitu Decision Tree 0,806, Naive Bayes 0,789, dan k-NN 0,808. Yang membedakan adalah recall kelas selamat: Decision Tree hanya 0,598, Naive Bayes 0,748, dan k-NN 0,692.

Model akhir Decision Tree pada 179 data uji mencapai akurasi 0,788. Angka itu melonjak menjadi 1,000 begitu kolom `alive` dimasukkan, karena kolom tersebut adalah label yang ditulis ulang.

## Pertanyaan yang dijawab

1. Bagaimana menyusun pra-pemrosesan yang tidak membocorkan data uji ke data latih?
2. Apakah tiga algoritma memberi kesimpulan yang sama pada akurasi, presisi, dan recall?
3. Mengapa hasil Python dan Weka berbeda, dan atribut mana yang membuat evaluasi palsu?

## Konfigurasi

| Aspek | Nilai |
|---|---|
| Data | `titanic.csv` 891 baris, 15 kolom (seaborn) |
| Data Weka | `titanic_weka.csv` 891 baris, 8 kolom, nilai hilang `?` |
| Atribut dipakai | pclass, sex, age, sibsp, parch, fare, embarked |
| Pembagian | 80/20, stratifikasi, random_state 42 |
| Validasi | 10-fold cross-validation, seed 42 |
| Model | DecisionTree depth 4, GaussianNB, k-NN k=5 |
| Imputasi | median (numerik), modus (kategorikal) |
| Versi | Python 3.13.12, pandas 2.3.3, scikit-learn 1.8.0, Weka 3.8.6 |

## Hasil Python

| Model | Akurasi | Presisi | Recall | F1 |
|---|---|---|---|---|
| Decision Tree | 0,806 | 0,854 | 0,598 | 0,698 |
| Naive Bayes | 0,789 | 0,718 | 0,748 | 0,731 |
| k-NN (k=5) | 0,808 | 0,786 | 0,692 | 0,733 |

Confusion matrix data uji dalam urutan baris aktual dan kolom prediksi: [103, 7] dan [31, 38]. Model melewatkan 31 dari 69 penumpang yang sebenarnya selamat.

## Hasil Weka

| Algoritma | Benar / 891 | Akurasi (%) | Presisi ya | Recall ya | F1 ya |
|---|---|---|---|---|---|
| J48 | 723 | 81.14 | 0,830 | 0,640 | 0,723 |
| NaiveBayes | 697 | 78.23 | 0,808 | 0,567 | 0,667 |
| IBk (k=5) | 684 | 76.77 | 0,696 | 0,702 | 0,699 |

## Yang menarik dari angka ini

- Selisih akurasi pohon keputusan Python dan Weka hanya 0,6 poin karena J48 memangkas cabang (C4.5) sedangkan scikit-learn memakai CART tanpa pemangkasan bawaan.
- Selisih Naive Bayes jauh lebih besar, 9,5 poin presisi, dan penyebabnya bukan algoritma melainkan encoding: Python memecah pclass menjadi tiga kolom biner, Weka memperlakukannya sebagai satu atribut nominal.
- k-NN Python unggul 4,2 poin atas IBk karena standardisasi z-score, sedangkan Weka mengukur jarak memakai rentang atribut sehingga `fare` yang bernilai besar mendominasi.
- Memberi bobot kelas menaikkan recall kelas selamat dari 0,551 menjadi 0,812, dengan biaya presisi turun dari 0,844 menjadi 0,644.


## Hasil RapidMiner AI Studio

Proses `rapidminer/proses_titanic.rmp` dijalankan pada AI Studio 2609 dengan pembagian 70/30
bertingkat dan imputasi di cabang pelatihan. Panel Results memberi akurasi 78,19 persen, presisi
kelas ya 97,87 persen, recall kelas ya 46,00 persen, dan F-measure 62,16 persen pada 266 baris uji.
Angka ini 3,0 poin di bawah J48 karena validasinya satu pembagian, bukan 10 lipatan, dan karena
Replace Missing Values mengisi rata-rata, bukan median.

## Batasan

Data hanya 891 baris dan 342 di antaranya selamat, sehingga selisih beberapa kasus sudah menggeser recall dua sampai tiga poin. Percobaan memakai satu pembagian data dengan satu seed. RapidMiner diuji dengan satu pembagian 70/30 karena operator Cross Validation tidak tersedia pada edisi yang terpasang.

## Isi repositori

```
data/     titanic.csv, titanic_weka.csv, titanic_weka.arff
src/      praktikum12.py, csv_ke_arff.py, jalankan_weka.sh
hasil/    keluaran12.txt, weka_*.txt, hasil_12.json, kelompok_kolom_titanic.csv
gambar/   confusion matrix, kurva kebocoran, perbandingan model
```

## Menjalankan ulang

```
py -3.13 -m pip install -r requirements.txt
py -3.13 src/csv_ke_arff.py
py -3.13 src/praktikum12.py > hasil/keluaran12.txt
WEKA=/path/ke/weka.jar bash src/jalankan_weka.sh
```

## Sitasi dan lisensi

Data: Waskom, M. L. (2021). seaborn: Statistical data visualization. Journal of Open Source Software, 6(60), 3021. Kode: MIT.
