PAKET SIMULASI DINAMIKA ROTASI FORD F-750
==========================================

Isi paket
---------
1. F750_SIMULINK.m
   Skrip MATLAB untuk:
   - menetapkan parameter model sesuai paper;
   - membuat model Simulink bernama F750_Dinamika_Rotasi.slx;
   - memasukkan blok MATLAB Function yang menghitung dinamika rotasi;
   - menjalankan simulasi;
   - mengekspor data ke f750_output.csv.

2. f750_plot.gp
   Skrip Gnuplot untuk membaca f750_output.csv dan menghasilkan
   f750_grafik_simulasi.png (empat grafik).

Cara menjalankan
----------------
A. MATLAB + Simulink
1. Ekstrak seluruh file ke satu folder.
2. Buka MATLAB, arahkan Current Folder ke folder tersebut.
3. Jalankan:
      F750_SIMULINK
4. Skrip akan membuat dan membuka F750_Dinamika_Rotasi.slx, menjalankan
   simulasi, serta menghasilkan f750_output.csv.
5. Untuk menjalankan ulang model, buka F750_Dinamika_Rotasi.slx lalu tekan Run.

B. Gnuplot
1. Pastikan f750_output.csv sudah dibuat dengan menjalankan skrip MATLAB.
2. Buka terminal/command prompt pada folder yang sama.
3. Jalankan:
      gnuplot f750_plot.gp
4. Hasil grafik ada pada f750_grafik_simulasi.png.

Parameter utama yang dapat diubah
---------------------------------
G    = gradien jalan (%), default 10
m    = massa operasi (kg), default 12000
v0   = kecepatan awal, default 60 km/jam
ad   = perlambatan target (m/s^2), default 1
rw   = radius gulir roda (m), default 0.5154
Iw   = inersia total roda (kg.m^2), default 83
Ts   = waktu cuplik (s), default 0.02 (DAQ 50 Hz)

Model matematis yang digunakan
------------------------------
theta = atan(G/100)
Fb    = m*g*sin(theta) + m*ad
Tb    = Fb*rw + (Iw/rw)*ad
omega(t) = max(v0/rw - (ad/rw)*t, 0)
v(t)     = max(v0 - ad*t, 0)
phi(t)   = (v0/rw)*t - 0.5*(ad/rw)*t^2
P(t)     = Tb*omega(t)

Batasan dan catatan
-------------------
- Implementasi ini merupakan model dasar rotasi dengan perlambatan konstan
  (pure rolling), sesuai Persamaan (1)-(3) paper.
- Skrip ini belum mengimplementasikan seluruh rantai instrumentasi paper:
  model slip dua poros, kurva ban mu-slip, sensor wheel-speed dengan
  kuantisasi/derau, akselerometer terfilter, estimator torsi, dan alarm
  Normal-Warning-Critical. Paket ini adalah fondasi simulasi plant rotasi.
- Model Simulink dibuat secara otomatis melalui MATLAB/Simulink. Diperlukan
  MATLAB dengan Simulink dan dukungan MATLAB Function/Stateflow.
- Hasil adalah prediksi simulasi, bukan validasi eksperimen kendaraan nyata.
- Persamaan dan parameter mengacu pada DinamicRot_Simulasi.pdf, khususnya
  Tabel 2, Persamaan (1)-(3), serta pembahasan gerak rotasi roda.
