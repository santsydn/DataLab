# DataLab Mini
DataLab merupakan aplikasi berbasis Streamlit untuk melakukan analisis Machine Learning, khususnya Supervised Learning dan Unsupervised Learning. Metode yang tersedia pada Supervised Learning adalah Logistic Regression dan Random Forest, sedangkan untuk metode clustering yang tersedia pada Unsupervised Learning adalah K-Means, Gaussian Mixture Model (GMM), dan DBSCAN.

# Tujuan DataLab
1. Memudahkan pengguna dalam menerapkan metode Supervised Learning dan Unsupervised Learning.
2. Memudahkan analisis dengan algoritma dan parameter yang sesuai.
3. Menampilkan hasil analisis dalam bentuk yang mudah dipahami berupa tabel, metrik, dan visualisasi.
4. Memungkinkan pengguna menggunakan dataset yang berbeda tanpa harus mengubah kode program atau melakukan pemrograman ulang.

# Fitur dan Algoritma DataLab
1. Upload data
Pengguna dapat mengupload dataset dalam format CSV. Setelah data terupload akan muncul:
- Jumlah observasi dan variabel.
- Jumlah keseluruhan missing values.
- Preview 20 baris pertama dataset.
- Tipe data dan jumlah missing values setiap variabel.

2. Supervised Learning
Fitur ini digunakan untuk memodelkan berdasarkan variabel target yang ditentukan. Pengguna dapat memilih jenis kasus, variabel target, variabel fitur, algoritma, serta parameter model. Selain itu, pengguna juga dapat mengatur parameter algoritma dan proporsi data training serta testing.
Pada Supervised Laerning tersedia algoritma:
- Logistic Regression yang dapat digunakan untuk permasalahan klasifikasi.
- Random Forest dapat digunakan untuk permasalahan klasifikasi maupun regresi.

3. Unsupervised Learning
Fitur ini untuk mengelompokkan data berdasarkan kemiripan karakteristik tanpa memerlukan variabel target. Algoritmanya:
- K-Means yang dapat mengelompokkan data berdasarkan kedekatan terhadap pusat cluster.
- Gaussian Mixture Model (GMM) dapat melakukan clustering dengan pendekatan distribusi probabilitas Gaussian.
- DBSCAN yang dapat membentuk cluster berdasarkan kepadatan data dan dapat mengidentifikasi noise.
  
4. Result 
Fitur ini digunakan untuk menampilkan hasil analisis yang telah dijalankan, berupa
- Metrik evaluasi model.
- Tabel hasil prediksi untuk Supervised Learning.
- Tabel hasil pengelompokan untuk Unsupervised Learning.
- Visualisasi hasil analisis.
- Fitur unduh hasil dalam format CSV.

# Syarat Penggunaan DataLab
1. Memiliki Python, Library atau package yang tercantum pada file requirements.txt, dan browser untuk mengakses aplikasi sebelum dijalankan.
2. Dataset yang digunakan berformat CSV dengan ukuran maksimal 5 MB, memiliki jumlah baris antara 1 sampai 5.000 baris, dan memiliki maksimal 30 variabel fitur yang dipilih dalam satu analisis.

# Struktur Folder Proyek DataLab
1. app.py sebagai file utama yang menjalankan aplikasi Streamlit dan mengatur tampilan serta interaksi pengguna.
2. ml_project.py yang berisi fungsi pemrosesan data, pemodelan Machine Learning, evaluasi, dan visualisasi.
3. requirements.txt yang berisi daftar library yang diperlukan untuk menjalankan aplikasi.
4. README.md yang berisi deskripsi aplikasi dan petunjuk penggunaan.

# Instalasi dan Cara Menjalankan DataLab
1. Unduh atau clone repository DataLab dari Github.
2. Buka folder proyek menggunakan Visual Studio Code.
3. Pastikan Python sudah terinstal pada perangkat.
4. Instal seluruh library yang diperlukan dengan menjalankan perintah berikut: 
python -m pip install -r requirements.txt
5. Setelah instalasi selesai, jalankan aplikasi dengan menjalankan perintah berikut di terminal:
python -m streamlit run app.py
6. Aplikasi akan terbuka dan siap untuk digunakan.

# Cara Menggunakan DataLab
1. Home
Halaman ini menampilkan nama dan deskripsi singkat aplikasi serta informasi anggota kelompok. Pengguna dapat memilih menu yang tersedia melalui navigasi di bagian samping.
2. Upload Data
- Pilih menu Upload Data.
- Klik tombol browse files.
- Pilih dataset berformat CSV yang ingin diupload dari perangkat.
- Pastikan dataset memenuhi kriteria dataset pada syarat penggunaan aplikasi.
- Setelah dataset berhasil diupload, aplikasi akan menampilkan informasi dataset, preview data, tipe variabel, dan jumlah missing values.
3. Supervised Learning
- Pilih menu Supervised.
- Tentukan jenis kasus klasifikasi atau regresi.
- Pilih variabel target yang ingin diprediksi.
- Pilih variabel fitur yang akan digunakan.
- Pilih algoritma yang tersedia.
- Atur parameter algoritma sesuai kebutuhan.
- Tentukan proporsi data testing.
- Klik tombol Jalankan Analisis untuk memulai pemodelan.
- Setelah proses selesai, hasil analisis dapat dilihat pada menu Results.
4. Unsupervised Learning
- Pilih menu Unsupervised.
- Pilih variabel yang ingin digunakan dalam proses clustering.
- Tentukan algoritma clustering yang ingin digunakan.
- Atur jumlah cluster yang ingin digunakan.
- Klik tombol Jalankan Clustering.
- Setelah proses selesai, hasil pengelompokan dapat dilihat pada menu Results.
5. Result
- Pilih menu Results untuk melihat hasil analisis.
- Pada hasil Supervised Learning, pengguna dapat melihat metrik evaluasi, tabel hasil prediksi, dan visualisasi.
- Pada hasil Unsupervised Learning, pengguna dapat melihat metrik evaluasi, tabel hasil clustering, dan visualisasi cluster.
- Klik tombol unduh yang tersedia untuk menyimpan hasil analisis dalam format CSV.

# Akses DataLab
Aplikasi DataLab dapat diakses 
melalui repository GitHub dan tautan deployment berikut:

Repository GitHub: (https://github.com/jovianarisw/DataLab)

Aplikasi Web: (https://datalab-ponwptszciyjtnagdq7kps.streamlit.app/)


# Anggota Kelompok dan Pembagian Tugas
1. Faya Syifa Nuraini (24031030010) - Penyusunan Kode, Revisi README, Penambahan Upload Data, Penambahan Desain
2. Santang Sayidina Iqbar (24031030012) - Home, Upload Data, Preprocessing, Penyusunan Kode, Deployment
3. Rizky Indra Setiawan (24031030013) - Testing, Debugging
4. Jovita Ananda Nariswari (24031030020) - README, Repository GitHub, Penyusunan Kode
5. Yuyun Andini Susilowati (24031030022) - Desain UI/UX, Home, dan Penyajian Hasil

# Sumber dan Referensi
Sebagian kode diadaptasi dari contoh resmi scikit-learn (BSD-3-Clause) dengan bantuan AI Claude dan ChatGPT.
Rincian referensi ada di komentar setiap bagian ml_project.py.