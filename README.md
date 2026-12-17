# Mini Project ML — Prediksi Keselamatan Penumpang Titanic

Praktikum 12 *Model dan Framework Machine Learning Berbasis Python* — Mata Kuliah Pembelajaran Mesin (INF10037),
Program Studi Pendidikan Informatika, Universitas PGRI Sumatera Barat.

**Penyusun:** Novallino Dfio Januari (NPM 2401100043)

## Tujuan
Membangun model klasifikasi sederhana (Scikit-Learn) yang memprediksi peluang selamat penumpang Titanic,
menyimpannya bersama praprosesnya dalam satu berkas, lalu membungkusnya menjadi aplikasi web (Streamlit/Gradio).
Notebook juga memuat latihan Scikit-Learn, TensorFlow/GradientTape, tiga API Keras, dan training loop PyTorch.

## Struktur Repositori
```
mini-project-ml/
├── README.md
├── requirements.txt
├── notebook/
│   └── P12_2401100043_Novallino_Dfio_Januari.ipynb   # Kegiatan 1-6 + jawaban evaluasi
├── handson-ml2-master/datasets/titanic/train.csv      # sumber data
├── app_streamlit.py                                   # aplikasi utama
├── app_gradio.py                                      # alternatif (Gradio)
└── model_titanic.joblib                               # pipeline terlatih (praproses + Random Forest)
```

## Instalasi
Disarankan memakai virtual environment, Python 3.10+.
```bash
pip install -r requirements.txt
```

## Cara Menjalankan
**Aplikasi Streamlit** (jalankan dari folder yang berisi `model_titanic.joblib`):
```bash
streamlit run app_streamlit.py
```
**Aplikasi Gradio (opsional):** `pip install gradio` lalu `python app_gradio.py`.

**Notebook:** buka `notebook/P12_2401100043_Novallino_Dfio_Januari.ipynb` dan jalankan semua sel
(*Run All*). Sel pertama mengunduh dataset otomatis bila belum ada. Model dan berkas hasil latihan
disimpan di folder kerja notebook; salin `model_titanic.joblib` ke folder utama bila ingin memakainya di aplikasi.
Bila mengulang model dari nol, jalankan sel Kegiatan 6.

## Model dan Hasil
- Fitur: `Pclass, Sex, Age, SibSp, Parch, Fare, Embarked`.
- Pipeline: `ColumnTransformer` (imputasi median untuk numerik; imputasi modus + One-Hot untuk kategorikal) → `RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)`.
- Akurasi validasi silang 5-fold:

| Model | Akurasi CV |
|---|---|
| Baseline (kelas mayoritas) | 0,616 |
| Regresi Logistik | 0,786 |
| Random Forest (dipakai) | 0,822 |

- Uji aplikasi (masukan bawaan: kelas 3, pria, usia 28, Fare 14,45, pelabuhan S): peluang selamat 10,9% → "TIDAK SELAMAT".

## Sumber Data
Dataset Titanic dari repositori *Hands-On Machine Learning* (A. Géron):
<https://github.com/ageron/handson-ml2/tree/master/datasets/titanic>

## Keterbatasan
- Model dilatih pada ±891 baris data historis; prediksi adalah **peluang berdasarkan pola data, bukan kepastian**.
- Akurasi ±82% berarti sekitar 1 dari 5 prediksi bisa keliru.
- Data mencerminkan bias historis (mis. kelas tiket dan jenis kelamin) dan tidak boleh dipakai untuk keputusan nyata.
- Berkas `.joblib` bergantung pada versi scikit-learn; gunakan versi pada `requirements.txt`.
- Pada dataset kecil, selisih satu prediksi mengubah akurasi cukup besar, sehingga perbandingan model tidak boleh terlalu dipercaya.
