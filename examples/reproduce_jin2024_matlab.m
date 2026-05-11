% Reproduce Jin et al. 2024 with the original MATLAB BO EM3D matrix.
% Writes output/jin2024_matlab_results.mat and output/jin2024_matlab_dispersion.png.

clear; clc;

repo = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(repo, 'bo-matlab', 'modules'));

qe = 1.60217662e-19;
me = 9.10938356e-31;
mp = 1.6726219e-27;
epsilon0 = 8.854187817e-12;
mu0 = 4*pi*1e-7;
c2 = 299792458.0^2;
c0 = sqrt(c2);
kB = 1.38064852e-23;
munit = mp;

B0 = 6.5e-9;
theta_deg = 30.0;
J = 8;
N = 3;
iem = 1;

hp = [
    0.60,  20.0,   20.0,   458.0,   93.0;
    1.50,  10.1,   10.0,   0.0175,  -2.38;
    0.90,  77.7,   87.4,   0.0412,  -4.22;
    0.346, 999.0,  895.0,  0.376,   -55.7
];
el = [
    3.59,   2.16,   2.21,   0.0367,   92.1;
    0.535,  9.81,   12.7,   576.0,   -125.0;
    0.0315, 49.6,   72.1,   1143.0, -1014.0;
    0.0099, 631.0,  7384.0, 13922.0, 19998.0;
    0.0043, 9970.0, 4857.0, 18953.0, 16026.0
];

S = size(hp, 1) + size(el, 1);
qs0 = zeros(1, S);
ms0 = zeros(1, S);
ns0 = zeros(1, S);
Tzs0 = zeros(1, S);
Tps0 = zeros(1, S);
alphas = ones(1, S);
Deltas = ones(1, S);
vdsz0 = zeros(1, S);
vdsx0 = zeros(1, S);
vdsy0 = zeros(1, S);
vdsr0 = zeros(1, S);
nus = zeros(1, S);
imus = ones(1, S);

idx = 0;
for ii = 1:size(hp, 1)
    idx = idx + 1;
    qs0(idx) = 1.0;
    ms0(idx) = 1.0;
    ns0(idx) = hp(ii, 1) * 1e6;
    Tps0(idx) = mp * (hp(ii, 2) * 1e3)^2 / (2 * qe);
    Tzs0(idx) = mp * (hp(ii, 3) * 1e3)^2 / (2 * qe);
    vdsr0(idx) = hp(ii, 4) * 1e3 / c0;
    vdsz0(idx) = hp(ii, 5) * 1e3 / c0;
end
for ii = 1:size(el, 1)
    idx = idx + 1;
    qs0(idx) = -1.0;
    ms0(idx) = me / mp;
    ns0(idx) = el(ii, 1) * 1e6;
    Tps0(idx) = me * (el(ii, 2) * 1e3)^2 / (2 * qe);
    Tzs0(idx) = me * (el(ii, 3) * 1e3)^2 / (2 * qe);
    vdsr0(idx) = el(ii, 4) * 1e3 / c0;
    vdsz0(idx) = el(ii, 5) * 1e3 / c0;
end

qs = qs0 * qe;
ms = ms0 * munit;
Tzs = Tzs0 * qe / kB;
Tps = Tps0 * qe / kB;
vdsz = vdsz0 * c0;
vdsx = vdsx0 * c0;
vdsy = vdsy0 * c0;
vdsr = vdsr0 * c0;
wps = sqrt(ns0 .* qs.^2 ./ ms / epsilon0);
wps2 = wps.^2;
wcs = B0 * qs ./ ms;
vtzs = sqrt(2 * kB * Tzs ./ ms);
lmdT = Tzs ./ Tps;

nrsab = ones(1, S);
rsab = zeros(2, S);
rsab(1, :) = 1.0;
Tpsab = zeros(2, S);
Tpsab(1, :) = Tps;
Tpsab(2, :) = alphas .* Tps;
vtpsab = sqrt(2 * kB * Tpsab ./ ms);
lmdTab = zeros(2, S);
lmdTab(1, :) = Tzs ./ Tpsab(1, :);
lmdTab(2, :) = Tzs ./ Tpsab(2, :);
rhocsab = zeros(2, S);
rhocsab(1, :) = sqrt(kB * Tpsab(1, :) ./ ms) ./ wcs;
rhocsab(2, :) = sqrt(kB * Tpsab(2, :) ./ ms) ./ wcs;
bsab = zeros(2, S);
bsab(1, :) = vdsr ./ vtpsab(1, :);
bsab(2, :) = vdsr ./ vtpsab(2, :);
Asab = zeros(2, S);
Asab(1, :) = exp(-bsab(1, :).^2) + sqrt(pi) * bsab(1, :) .* erfc(-bsab(1, :));
Asab(2, :) = exp(-bsab(2, :).^2) + sqrt(pi) * bsab(2, :) .* erfc(-bsab(2, :));

jds = find(imus == 0);
Ns = (2 * N + 1) + 0 .* (1:S);
Ns(jds) = nrsab(jds);
Nss = floor((Ns - 1) / 2);
SNJ = sum(Ns) * J;
SNJ1 = SNJ + S;
SNJ3 = 3 * SNJ1;
NN = SNJ3 + 6;

if J == 8
    bzj(1) = -1.734012457471826E-2 - 4.630639291680322E-2i;
    bzj(2) = -7.399169923225014E-1 + 8.395179978099844E-1i;
    bzj(3) = 5.840628642184073 + 9.536009057643667E-1i;
    bzj(4) = -5.583371525286853 - 1.120854319126599E1i;
    bzj(5) = -5.583371525286862 + 1.120854319126599E1i;
    bzj(6) = 5.840628642184085 - 9.536009057643700E-1i;
    bzj(7) = -7.399169923224977E-1 - 8.395179978099826E-1i;
    bzj(8) = -1.734012457471826E-2 + 4.630639291680322E-2i;
    czj(1) = 2.237687725134293 - 1.625940856173727i;
    czj(2) = 1.465234126106004 - 1.789620129162444i;
    czj(3) = 0.8392539817232638 - 1.891995045765206i;
    czj(4) = 0.2739362226285564 - 1.941786875844713i;
    czj(5) = -0.2739362226285564 - 1.941786875844713i;
    czj(6) = -0.8392539817232638 - 1.891995045765206i;
    czj(7) = -1.465234126106004 - 1.789620129162444i;
    czj(8) = -2.237687725134293 - 1.625940856173727i;
else
    error('This script currently supports J=8 only.');
end

wn = abs(wcs(1));
wpi = sqrt(ns0(1) * qe^2 / (epsilon0 * mp));
kn = wpi / c0;

k_norm = linspace(0.03, 0.50, 20);
k_si = k_norm * kn;
omega_r = zeros(size(k_norm));
omega_i = zeros(size(k_norm));
theta = theta_deg * pi / 180;

for ik = 1:numel(k_si)
    kpar = k_si(ik) * cos(theta);
    kperp = k_si(ik) * sin(theta);
    kz = kpar;
    kx = kperp;
    run(fullfile(repo, 'bo-matlab', 'modules', 'bo_em3d_matrix.m'));
    omega = eig(full(M));
    mask = abs(real(omega)) < 3.0 & imag(omega) > 1e-10;
    if any(mask)
        wf = omega(mask);
    else
        mask_lf = abs(real(omega)) < 3.0;
        if any(mask_lf)
            wf = omega(mask_lf);
        else
            wf = omega;
        end
    end
    [~, imax] = max(imag(wf));
    omega_r(ik) = real(wf(imax));
    omega_i(ik) = imag(wf(imax));
end

wr_n = omega_r / wn;
wi_n = omega_i / wn;
outdir = fullfile(repo, 'output');
if ~exist(outdir, 'dir')
    mkdir(outdir);
end
save(fullfile(outdir, 'jin2024_matlab_results.mat'), 'k_norm', 'omega_r', 'omega_i', 'wr_n', 'wi_n', 'wn', 'kn', 'B0', 'theta_deg');

fig = figure('Visible', 'off', 'Position', [100 100 1000 420]);
subplot(1,2,1);
plot(k_norm, wr_n, 'b-', 'LineWidth', 1.5); hold on;
plot(0.19, 0.15, 'ro', 'MarkerFaceColor', 'r');
xlabel('k / k_n'); ylabel('\omega_r / \omega_{cp}');
title('MATLAB BO real frequency'); grid on;
subplot(1,2,2);
plot(k_norm, wi_n, 'm-', 'LineWidth', 1.5); hold on;
yline(0, 'k--');
xlabel('k / k_n'); ylabel('\omega_i / \omega_{cp}');
title('MATLAB BO growth rate'); grid on;
exportgraphics(fig, fullfile(outdir, 'jin2024_matlab_dispersion.png'), 'Resolution', 200);
close(fig);

idx019 = find(abs(k_norm - 0.19) == min(abs(k_norm - 0.19)), 1);
fprintf('MATLAB Jin2024: k/k_n=%.3f, wr/wcp=%.6f, wi/wcp=%.6f\n', k_norm(idx019), wr_n(idx019), wi_n(idx019));
