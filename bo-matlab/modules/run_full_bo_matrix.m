% run_full_bo_matrix.m
% Run the FULL original bo_em3d_matrix.m with Muschietti17 parameters
% to get authoritative matrix and eigenvalues for comparison.

clear; clc;

% ===== Muschietti17 normalized units setup =====
c2 = 300^2;
epsilon0 = 1.0;
mu0 = 1/(c2*epsilon0);
kB = 1.0;
qe = 1.0;
mp = 1.0;
munit = mp;

iem = 1;  sp = 0;  N = 3;  J = 8;
S = 3;  B0 = 1.0;

% Species (from Muschietti17 bo.in)
qs0 = [1.0, 1.0, -1.0];
ms0 = [1.0, 1.0, 1.1111e-3];
ns0 = [0.8, 0.2, 1.0];
Tzs0 = [0.111, 0.111, 0.010];
Tps0 = [0.111, 0.111, 0.010];
alphas = [1.0, 1.0, 1.0];
Deltas = [1.0, 1.0, 1.0];
vdsz0 = [0, 0, 0];
vdsx0 = [-8.333e-3, 3.333e-2, 0];
vdsy0 = [0, 0, 0];
vdsr0 = [0, 0, 0];
nus0 = [0, 0, 0];
imus = [0, 0, 1];

% ===== Initialize (mirrors bo_initialize.m) =====
for s = 1:S
    qs(s) = qs0(s)*qe;  ms(s) = ms0(s)*munit;
    Tzs(s) = Tzs0(s)*qe/kB;  Tps(s) = Tps0(s)*qe/kB;
    vdsz(s) = vdsz0(s)*sqrt(c2);  vdsx(s) = vdsx0(s)*sqrt(c2);
    vdsy(s) = vdsy0(s)*sqrt(c2);  vdsr(s) = vdsr0(s)*sqrt(c2);
    nus(s) = nus0(s);
    
    if alphas(s)==1 || Deltas(s)==1
        rsab(1,s)=1; rsab(2,s)=0; nrsab(s)=1;
    else
        rsab(1,s)=(1-alphas(s)*Deltas(s))/(1-alphas(s));
        rsab(2,s)=alphas(s)*(Deltas(s)-1)/(1-alphas(s));
        nrsab(s)=2;
    end
end

vtzs = sqrt(2*kB*Tzs./ms);
vtps = sqrt(2*kB*Tps./ms);
wps = sqrt(ns0.*qs.^2./ms/epsilon0);
wcs = B0*qs./ms;
wps2 = wps.^2;

for s = 1:S
    Tpsab(1,s)=Tps(s);  Tpsab(2,s)=alphas(s)*Tps(s);
    vtpsab(1,s)=sqrt(2*kB*Tpsab(1,s)/ms(s));
    vtpsab(2,s)=sqrt(2*kB*Tpsab(2,s)/ms(s));
    rhocsab(1,s)=sqrt(kB*Tpsab(1,s)/ms(s))/wcs(s);
    rhocsab(2,s)=sqrt(kB*Tpsab(2,s)/ms(s))/wcs(s);
    bsab(1,s)=vdsr(s)/vtpsab(1,s);  bsab(2,s)=vdsr(s)/vtpsab(2,s);
    Asab(1,s)=exp(-bsab(1,s)^2)+sqrt(pi)*bsab(1,s)*erfc(-bsab(1,s));
    Asab(2,s)=exp(-bsab(2,s)^2)+sqrt(pi)*bsab(2,s)*erfc(-bsab(2,s));
end
lmdTab = [Tzs./Tpsab(1,:); Tzs./Tpsab(2,:)];

% Normalization
wn = abs(wcs(1));
wpi = sqrt(wps2(1)+wps2(2));
kn = wpi/sqrt(c2);

% J-pole J=8
bzj(1)=-0.017340112270401-0.046306439626294i;
bzj(2)=-0.739917811220052+0.839518284620274i;
bzj(3)=5.840632105105495+0.953602751322040i;
bzj(4)=-5.583374181615043-11.208550459628098i;
bzj(5:8)=conj(bzj(1:4));
czj(1)=2.237687725134293-1.625941024120362i;
czj(2)=1.465234091939142-1.789620299603315i;
czj(3)=0.839253966367922-1.891995211531426i;
czj(4)=0.273936218055381-1.941787037576095i;
czj(5:8)=-conj(czj(1:4));

jds = find(imus==0);
Ns = (2*N+1)+0.*(1:S);  Ns(jds)=nrsab(jds);  Nss=floor((Ns-1)/2);

% Test point: theta=50 deg, k/kn=10
theta_val = 50;  k_norm = 10;
tr = theta_val*pi/180;
kz = cos(tr)*k_norm*kn;
kx = sin(tr)*k_norm*kn;

fprintf('=== Running original bo_em3d_matrix.m ===\n');
fprintf('k/kn=%.1f, theta=%.0f: kx=%.6e, kz=%.6e\n\n', k_norm, theta_val, kx, kz);

% ===== Call the original em3d matrix builder =====
run('bo_em3d_matrix');

% Solve eigenvalues
d = eig(full(M));
[wi, idx] = sort(imag(d), 'descend');
omega = d(idx);

fprintf('Eigenvalues (sorted by Im desc):\n');
for i = 1:min(15, length(omega))
    fprintf('  %2d: wr/wn=%12.6f, wi/wn=%12.6e\n', i, real(omega(i))/wn, imag(omega(i))/wn);
end

% Growing modes
growing = omega(imag(omega) > 1e-4);
fprintf('\nGrowing modes (Im>1e-4): %d\n', length(growing));
for i = 1:min(10, length(growing))
    fprintf('  wr/wn=%.6f, wi/wn=%.6e\n', real(growing(i))/wn, imag(growing(i))/wn);
end

% Export the FULL matrix and key diagnostics
M_full = full(M);
save('muschietti17_M_full.mat', 'M_full', 'omega', 'wn', 'NN', 'SNJ', 'SNJ1', 'SNJ3', ...
    'csnj', 'b11snj', 'b12snj', 'b13snj', 'b21snj', 'b22snj', 'b23snj', 'b31snj', 'b32snj', 'b33snj', ...
    'b11s', 'b12s', 'b13s', 'b21s', 'b22s', 'b23s', 'b31s', 'b32s', 'b33s', ...
    'kx', 'kz', 'k_norm', 'theta_val');

fprintf('\nSaved full M matrix (NN=%d) and eigenvalues to muschietti17_M_full.mat\n', NN);
