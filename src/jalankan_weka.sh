#!/usr/bin/env bash
# Menjalankan tiga algoritma Weka dengan FilteredClassifier, 10-fold cross-validation.
# Butuh weka.jar (Weka 3.8.6) dan Java. Sesuaikan WEKA dengan lokasi weka.jar.
set -e
WEKA="${WEKA:-weka.jar}"
for spec in "weka.classifiers.trees.J48:j48" "weka.classifiers.bayes.NaiveBayes:nb" \
            "weka.classifiers.lazy.IBk:ibk"; do
  KELAS="${spec%%:*}"; TAG="${spec##*:}"
  java --add-opens java.base/java.lang=ALL-UNNAMED -cp "$WEKA" \
    weka.classifiers.meta.FilteredClassifier \
    -F weka.filters.unsupervised.attribute.ReplaceMissingValues \
    -W "$KELAS" -t data/titanic_weka.arff -x 10 > "hasil/weka_${TAG}.txt" 2>&1
  echo "$TAG selesai, lihat hasil/weka_${TAG}.txt"
done
