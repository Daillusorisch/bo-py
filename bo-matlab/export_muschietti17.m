% export_muschietti17.m — export matrix diagnostic for Python comparison
clear; clc;

c2 = 300^2; epsilon0 = 1.0; mu0 = 1/(c2*epsilon0);
kB = 1.0; qe = 1.0; mp = 1.0;

S = 3; iem = 1; B0 = 1.0; N = 3; J = 8; imethod = 1;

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

munit = mp;
qs = qs0 * qe; ms = ms0 * munit;
Tzs = Tzs0 * qe / kB; Tps = Tps0 * qe / kB;
vdsz = vdsz0 * sqrt(c2); vdsx = vdsx0 * sqrt(c2);
vdsy = vdsy0 * sqrt(c2); vdsr = vdsr0 * sqrt(c2); nus = nus0;

for s = 1:S
    if alphas(s) == 1 || Deltas(s) == 1
        rsab(1,s) = 1; rsab(2,s) = 0; nrsab(s) = 1;
    else
        rsab(1,s) = (1-alphas(s)*Deltas(s))/(1-alphas(s));
        rsab(2,s) = alphas(s)*(Deltas(s)-1)/(1-alphas(s));
        nrsab(s) = 2;
    end
end

vtzs = sqrt(2*kB*Tzs./ms); vtps = sqrt(2*kB*Tps./ms);
wps = sqrt(ns0'.*qs.^2./ms/epsilon0); wcs = B0*qs./ms; wps2 = wps.^2;

for s = 1:S
    Tpsab(1,s) = Tps(s); Tpsab(2,s) = alphas(s)*Tps(s);
    vtpsab(1,s) = sqrt(2*kB*Tpsab(1,s)/ms(s));
    vtpsab(2,s) = sqrt(2*kB*Tpsab(2,s)/ms(s));
    rhocsab(1,s) = sqrt(kB*Tpsab(1,s)/ms(s))/wcs(s);
    rhocsab(2,s) = sqrt(kB*Tpsab(2,s)/ms(s))/wcs(s);
    bsab(1,s) = vdsr(s)/vtpsab(1,s); bsab(2,s) = vdsr(s)/vtpsab(2,s);
    Asab(1,s) = exp(-bsab(1,s)^2)+sqrt(pi)*bsab(1,s)*erfc(-bsab(1,s));
    Asab(2,s) = exp(-bsab(2,s)^2)+sqrt(pi)*bsab(2,s)*erfc(-bsab(2,s));
end
lmdTab = [Tzs./Tpsab(1,:); Tzs./Tpsab(2,:)];

% J-pole J=8
bzj = [-0.017340112270401-0.046306439626294i, -0.739917811220052+0.839518284620274i, ...
    5.840632105105495+0.953602751322040i, -5.583374181615043-11.208550459628098i];
bzj = [bzj, conj(bzj)];
czj = [2.237687725134293-1.625941024120362i, 1.465234091939142-1.789620299603315i, ...
    0.839253966367922-1.891995211531426i, 0.273936218055381-1.941787037576095i];
czj = [czj, -conj(czj)];

wpi = sqrt(wps2(1)+wps2(2));
wn = abs(wcs(1)); kn = wpi/sqrt(c2);

theta = 50; k_norm = 10;
tr = theta*pi/180;
kz = cos(tr)*k_norm*kn; kx = sin(tr)*k_norm*kn;
k = sqrt(kz^2+kx^2);

jds = find(imus == 0);
Ns = zeros(1,S); Nss = zeros(1,S);
for s = 1:S
    if ismember(s, jds)
        Ns(s) = nrsab(s);
    else
        Ns(s) = 2*N+1; Nss(s) = N;
    end
end

SNJ = sum(Ns)*J;
SNJ1 = SNJ + S;
SNJ3 = 3*SNJ1;
NN = SNJ3 + 6;

if kz < 0, czjj = -czj; else, czjj = czj; end

kvtsab2 = zeros(2,S); kvtsab_arr = zeros(2,S);
for s = 1:S
    kvtsab2(1,s) = (kx*vtpsab(1,s))^2 + (kz*vtzs(s))^2;
    kvtsab2(2,s) = (kx*vtpsab(2,s))^2 + (kz*vtzs(s))^2;
    kvtsab_arr(1,s) = sqrt(kvtsab2(1,s));
    kvtsab_arr(2,s) = sqrt(kvtsab2(2,s));
end
asab = kx*rhocsab*sqrt(2);

csnj_out = zeros(1,SNJ);
b11snj_out = zeros(1,SNJ);
b11s_out = zeros(1,S); b22s_out = zeros(1,S); b33s_out = zeros(1,S);
An_out = zeros(2, 2*N+1);  % for electron (species 3) only

snj = 0;
for s = 1:S
    if ismember(s, jds)
        n_iter = 1:Ns(s);
        for n_val = n_iter
            iab = n_val;
            for j = 1:J
                snj = snj + 1;
                kv_val = kvtsab_arr(iab,s);
                csnj_out(snj) = czj(j)*kv_val + kz*vdsz(s) + kx*vdsx(s) - 1i*nus(s);
            end
        end
    else
        n_iter = -Nss(s):Nss(s);
        for ni = 1:length(n_iter)
            n_val = n_iter(ni);
            for j = 1:J
                snj = snj + 1;
                csnj_out(snj) = czjj(j)*kz*vtzs(s) + kz*vdsz(s) + kx*vdsx(s) - 1i*nus(s) + n_val*wcs(s);
            end
            % Store An for electron species
            for iab = 1:nrsab(s)
                as2 = 0.5*asab(iab,s)^2;
                gamn = besseli(n_val, as2, 1);
                An_out(iab, ni) = 4.0/Asab(iab,s)*gamn/2.0;
            end
        end
    end
    
    if imethod == 0
        b11s_out(s) = b11s_out(s) - wps2(s);
        b22s_out(s) = b22s_out(s) - wps2(s);
        b33s_out(s) = b33s_out(s) - wps2(s);
    elseif ismember(s, jds)
        b11s_out(s) = b11s_out(s) - wps2(s);
        b22s_out(s) = b22s_out(s) - wps2(s);
        b33s_out(s) = b33s_out(s) - wps2(s);
    end
end

fprintf('Export: NN=%d, SNJ=%d, SNJ1=%d\n', NN, SNJ, SNJ1);
fprintf('wn=%.6e, kn=%.6e\n', wn, kn);
fprintf('csnj[1]=%.6e%+.6ei, csnj[%d]=%.6e%+.6ei\n', ...
    real(csnj_out(1)), imag(csnj_out(1)), SNJ, real(csnj_out(SNJ)), imag(csnj_out(SNJ)));
fprintf('b11s=%s\n', mat2str(b11s_out(1:3), 6));

save('muschietti17_export.mat', ...
    'csnj_out', 'b11s_out', 'b22s_out', 'b33s_out', ...
    'SNJ', 'SNJ1', 'SNJ3', 'NN', 'S', 'N', 'J', 'imethod', ...
    'wps2', 'wcs', 'vtzs', 'vtps', 'Asab', ...
    'kx', 'kz', 'k', 'kn', 'wn', ...
    'An_out', 'asab', 'rhocsab', 'lmdTab');

fprintf('Saved to muschietti17_export.mat\n');
