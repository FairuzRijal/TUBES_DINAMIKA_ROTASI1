# f750_plot.gp
# Plot hasil simulasi Ford F-750 dari f750_output.csv
# Jalankan dari folder yang sama:
#   gnuplot f750_plot.gp
#
# File CSV dibuat oleh F750_SIMULINK.m.
# Kolom: time_s, omega_rad_s, rpm, angle_rad, vehicle_speed_m_s,
#        distance_m, torque_Nm, power_W, force_N

set datafile separator ","
set key outside
set grid
set term pngcairo size 1400,900 enhanced font "Arial,11"
set output "f750_grafik_simulasi.png"

# Abaikan baris header CSV dengan every ::1
set multiplot layout 2,2 title "Simulasi Dinamika Rotasi dan Pengereman Ford F-750"

set xlabel "Waktu (s)"
set ylabel "Kecepatan roda (rpm)"
set title "Kecepatan sudut roda"
plot "f750_output.csv" every ::1 using 1:3 with lines lw 2 title "Wheel speed"

set xlabel "Waktu (s)"
set ylabel "Kecepatan kendaraan (m/s)"
set title "Kecepatan translasi kendaraan"
plot "f750_output.csv" every ::1 using 1:5 with lines lw 2 title "Kecepatan kendaraan"

set xlabel "Waktu (s)"
set ylabel "Sudut putar (rad)"
set title "Perpindahan sudut roda"
plot "f750_output.csv" every ::1 using 1:4 with lines lw 2 title "Sudut putar"

set xlabel "Waktu (s)"
set ylabel "Daya pengereman (kW)"
set title "Daya pengereman"
plot "f750_output.csv" every ::1 using 1:($8/1000) with lines lw 2 title "Daya"

unset multiplot
set output
print "Grafik tersimpan sebagai f750_grafik_simulasi.png"
