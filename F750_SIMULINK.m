%% F750_SIMULINK.m
% Membuat model Simulink dinamika rotasi roda Ford F-750.
% Dasar model: DinamicRot_Simulasi.pdf, Persamaan (1)-(3), halaman 2-3.
% Semua parameter adalah asumsi/skenario simulasi, bukan data uji kendaraan nyata.

clear; clc;

%% PARAMETER (dapat diubah)
G       = 10;          % gradien jalan (%) - pilihan paper: 6, 8, 10, 12
m       = 12000;       % massa operasi (kg)
g       = 9.81;        % gravitasi (m/s^2)
v0      = 60/3.6;      % kecepatan awal (m/s)
ad      = 1.0;         % perlambatan target (m/s^2)
rw      = 0.5154;      % radius gulir roda (m)
Iw      = 83;          % inersia total roda (kg.m^2)
Ts      = 0.02;        % waktu cuplik (s), 50 Hz
tStop   = v0/ad;       % waktu berhenti ideal (s)

theta   = atan(G/100);
Fb      = m*g*sin(theta) + m*ad;
Tb      = Fb*rw + (Iw/rw)*ad;
omega0  = v0/rw;

fprintf('Gradien             : %.1f %%\n', G);
fprintf('Sudut jalan         : %.3f deg\n', rad2deg(theta));
fprintf('Gaya pengereman     : %.3f kN\n', Fb/1000);
fprintf('Torsi total roda    : %.3f kN.m\n', Tb/1000);
fprintf('Kecepatan awal roda : %.2f rpm\n', omega0*60/(2*pi));
fprintf('Waktu berhenti      : %.3f s\n', tStop);

%% BANGUN MODEL SIMULINK SECARA OTOMATIS
mdl = 'F750_Dinamika_Rotasi';
if bdIsLoaded(mdl), close_system(mdl,0); end
if exist([mdl '.slx'],'file'), delete([mdl '.slx']); end
new_system(mdl);
open_system(mdl);

set_param(mdl, ...
    'StopTime', num2str(tStop+1), ...
    'Solver', 'FixedStepDiscrete', ...
    'FixedStep', num2str(Ts), ...
    'SaveTime','on', 'TimeSaveName','tout');

% Input waktu dari Clock
add_block('simulink/Sources/Clock',[mdl '/Clock'], ...
    'Position',[35 85 65 105]);

% MATLAB Function menghasilkan besaran plant dari waktu simulasi.
blk = [mdl '/Model Rotasi dan Pengereman'];
add_block('simulink/User-Defined Functions/MATLAB Function',blk, ...
    'Position',[130 45 350 260]);

% Script MATLAB Function
rt = sfroot;
chart = rt.find('-isa','Stateflow.EMChart','Path',blk);
chart.Script = sprintf([ ...
'function [omega,rpm,phi,v,x,Tb_out,Pb,Fb_out] = plant(t)\n' ...
'%% Model rotasi roda, perlambatan konstan, dan torsi pengereman\n' ...
'G = %.15g; m = %.15g; g = %.15g; v0 = %.15g;\n' ...
'ad = %.15g; rw = %.15g; Iw = %.15g;\n' ...
'theta = atan(G/100);\n' ...
'Fb_out = m*g*sin(theta) + m*ad;\n' ...
'Tb_out = Fb_out*rw + (Iw/rw)*ad;\n' ...
'omega0 = v0/rw;\n' ...
'tstop = v0/ad;\n' ...
'tc = min(max(t,0),tstop);\n' ...
'omega = max(omega0 - (ad/rw)*tc,0);\n' ...
'rpm = omega*60/(2*pi);\n' ...
'phi = omega0*tc - 0.5*(ad/rw)*tc^2;\n' ...
'v = max(v0-ad*tc,0);\n' ...
'x = v0*tc - 0.5*ad*tc^2;\n' ...
'Pb = Tb_out*omega;\n' ...
'end\n'],G,m,g,v0,ad,rw,Iw);

% Output ports
names = {'omega_rad_s','wheel_speed_rpm','angle_rad','vehicle_speed_m_s', ...
         'distance_m','brake_torque_Nm','brake_power_W','braking_force_N'};
for k = 1:numel(names)
    y = 40 + (k-1)*42;
    add_block('simulink/Sinks/Out1',[mdl '/' names{k}], ...
        'Port',num2str(k),'Position',[450 y 480 y+18]);
    add_line(mdl,sprintf('Model Rotasi dan Pengereman/%d',k), ...
        sprintf('%s/1',names{k}),'autorouting','on');
end
add_line(mdl,'Clock/1','Model Rotasi dan Pengereman/1','autorouting','on');

% Mux + Scope untuk melihat keluaran utama
add_block('simulink/Signal Routing/Mux',[mdl '/Mux keluaran'], ...
    'Inputs','4','Position',[550 95 555 220]);
add_block('simulink/Sinks/Scope',[mdl '/Scope'], ...
    'Position',[630 125 690 190]);
for k = 1:4
    add_line(mdl,sprintf('Model Rotasi dan Pengereman/%d',k), ...
        sprintf('Mux keluaran/%d',k),'autorouting','on');
end
add_line(mdl,'Mux keluaran/1','Scope/1','autorouting','on');

save_system(mdl);
open_system(mdl);
fprintf('\nModel Simulink tersimpan sebagai %s.slx\n',mdl);

%% JALANKAN SIMULASI DAN SIAPKAN DATA UNTUK GNUPLOT
% Data analitik memakai persamaan yang sama dengan blok Simulink.
t = (0:Ts:(tStop+1))';
tc = min(t,tStop);
omega = max(omega0-(ad/rw).*tc,0);
rpm = omega*60/(2*pi);
phi = omega0.*tc - 0.5*(ad/rw).*tc.^2;
v = max(v0-ad.*tc,0);
x = v0.*tc - 0.5*ad.*tc.^2;
P = Tb.*omega;
Tvec = Tb*ones(size(t));
Fvec = Fb*ones(size(t));

data = table(t,omega,rpm,phi,v,x,Tvec,P,Fvec, ...
    'VariableNames',{'time_s','omega_rad_s','rpm','angle_rad', ...
    'vehicle_speed_m_s','distance_m','torque_Nm','power_W','force_N'});
writetable(data,'f750_output.csv');
fprintf('Data untuk Gnuplot tersimpan: f750_output.csv\n');

% Jalankan model Simulink
sim(mdl);
