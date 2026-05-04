% export_intermediates.m
% Export intermediate values from BO for cross-validation with Python port.
% Run this after setting up the coldplasma example parameters.
% Usage: copy this to bo-matlab/ folder, modify bo_setup.m, then run.

% --- Parameters matching Python coldplasma test ---
c2=(2.99792458E8)^2;
epsilon0=8.854187817E-12;
mu0=1/(c2*epsilon0);
kB=1.38064852e-23;
qe=1.60217662e-19;
munit=1.6726219e-27;

S=2; iem=1; B0=1.0e-7; N=1; J=8; imethod=0;
sp=0;

% Species params from bo.in for coldplasma
qs0=[1; -1];
ms0=[1; 0.0005447];
ns0=[8.7e6; 8.7e6];
Tzs0=[2.857e-3; 2.857e-3];
Tps0=[2.857e-3; 2.857e-3];
alphas=[1.0; 1.0];
Deltas=[1.0; 1.0];
vdsz0=[0; 0]; vdsx0=[0; 0]; vdsy0=[0; 0]; vdsr0=[0; 0];
nus0=[0; 0];
imus=[1; 1];

% --- Compute derived quantities (from bo_initialize.m) ---
qs=qs0*qe;
ms=ms0*munit;
Tzs=Tzs0*qe/kB;
Tps=Tps0*qe/kB;
vdsz=vdsz0*sqrt(c2);
vdsx=vdsx0*sqrt(c2);
vdsy=vdsy0*sqrt(c2);
vdsr=vdsr0*sqrt(c2);
nus=nus0;

% Loss cone params
for s=1:S
  if(alphas(s)==1 || Deltas(s)==1)
    rsab(1,s)=1; rsab(2,s)=0;
    nrsab(s)=1;
  else
    rsab(1,s)=(1-alphas(s)*Deltas(s))/(1-alphas(s));
    rsab(2,s)=alphas(s)*(Deltas(s)-1)/(1-alphas(s));
    nrsab(s)=2;
  end
end

vtzs=sqrt(2*kB*Tzs./ms);
vtps=sqrt(2*kB*Tps./ms);
wps=sqrt(ns0'.*qs.^2./ms/epsilon0);
wcs=B0*qs./ms;

% For loss cone
for s=1:S
  Tpsab(1,s)=Tps(s); Tpsab(2,s)=alphas(s)*Tps(s);
  vtpsab(1,s)=sqrt(2*kB*Tpsab(1,s)/ms(s));
  vtpsab(2,s)=sqrt(2*kB*Tpsab(2,s)/ms(s));
  rhocsab(1,s)=sqrt(kB*Tpsab(1,s)/ms(s))/wcs(s);
  rhocsab(2,s)=sqrt(kB*Tpsab(2,s)/ms(s))/wcs(s);
  bsab(1,s)=vdsr(s)/vtpsab(1,s); bsab(2,s)=vdsr(s)/vtpsab(2,s);
  Asab(1,s)=exp(-bsab(1,s)^2)+sqrt(pi)*bsab(1,s)*erfc(-bsab(1,s));
  Asab(2,s)=exp(-bsab(2,s)^2)+sqrt(pi)*bsab(2,s)*erfc(-bsab(2,s));
end
lmdTab = [Tzs./Tpsab(1,:); Tzs./Tpsab(2,:)];

% J-pole coefficients for J=8
bzj(1)=   -0.017340112270401 - 0.046306439626294i;
bzj(2)=   -0.739917811220052 + 0.839518284620274i;
bzj(3)=   5.840632105105495 + 0.953602751322040i;
bzj(4)=   -5.583374181615043 -11.208550459628098i;
czj(1)=   2.237687725134293 - 1.625941024120362i;
czj(2)=   1.465234091939142 - 1.789620299603315i;
czj(3)=   0.839253966367922 - 1.891995211531426i;
czj(4)=   0.273936218055381 - 1.941787037576095i;
bzj(5:8)=conj(bzj(1:4));
czj(5:8)=-conj(czj(1:4));

% --- Set up test point ---
k_over_kn = 0.01;
kn = wps(1)/sqrt(c2);
kz = k_over_kn * kn;
kx = 1e-30;
k = sqrt(kz^2+kx^2);

% Ns setup
jds=find(imus==0);
Ns = (2*N+1) + zeros(1,S);
Ns(jds)=nrsab(jds);
Nss=floor((Ns-1)/2);

SNJ = sum(Ns)*J;
SNJ1 = SNJ + S;

% --- Build matrix elements (from bo_em3d_matrix.m) ---
csnj_stored = zeros(1,SNJ);
b11snj_stored = zeros(1,SNJ);
b12snj_stored = zeros(1,SNJ);
b13snj_stored = zeros(1,SNJ);
b21snj_stored = zeros(1,SNJ);
b22snj_stored = zeros(1,SNJ);
b23snj_stored = zeros(1,SNJ);
b31snj_stored = zeros(1,SNJ);
b32snj_stored = zeros(1,SNJ);
b33snj_stored = zeros(1,SNJ);
b11s_out = zeros(1,S); b12s_out = zeros(1,S); b13s_out = zeros(1,S);
b21s_out = zeros(1,S); b22s_out = zeros(1,S); b23s_out = zeros(1,S);
b31s_out = zeros(1,S); b32s_out = zeros(1,S); b33s_out = zeros(1,S);

ids0 = zeros(1,S); ids1 = zeros(1,S); ids2 = zeros(1,S);

asab = kx*rhocsab*sqrt(2);
if kz<0; czjj=-czj; else; czjj=czj; end
kvtsab2=[(kx*vtpsab(1,:)).^2+(kz*vtzs).^2; (kx*vtpsab(2,:)).^2+(kz*vtzs).^2];
kvtsab=sqrt(kvtsab2);

snj=0;
wps2=wps.^2;

for s=1:S
  if s==1; ids0(s)=1; else; ids0(s)=sum(Ns(1:(s-1)))*J+1; end
  ids1(s)=ids0(s)-1+Ns(s)*J;
  ids2(s)=sum(Ns)*J+s;

  if ismember(s,jds)
    Nsss=1:Ns(s);
  else
    Nsss=-Nss(s):Nss(s);
  end

  for n=Nsss
    for j=1:J
      if ismember(s,jds)
        % unmagnetized
        iab=n;
        c_val = czj(j)*kvtsab(iab,s)+kz*vdsz(s)+kx*vdsx(s)-1i*nus(s);
        c_val_bare = czj(j)*kvtsab(iab,s);  % bare part for csnj
      else
        % magnetized
        c_val = czjj(j)*kz*vtzs(s)+kz*vdsz(s)+kx*vdsx(s)-1i*nus(s)+n*wcs(s);
        c_val_bare = czjj(j)*kz*vtzs(s)+n*wcs(s);
      end
      csnj_stored(snj+1) = c_val;
      
      % Store a few diagnostic values for the FIRST pole only
      if s==1 && n==0 && j==1
        c_first = c_val;
        c_bare_first = c_val_bare;
        czj_first = czj(j);
        czjj_first = czjj(j);
        bzj_first = bzj(j);
      end
      snj = snj + 1;
    end
  end
end

% Full matrix construction
SNJ3=3*SNJ1;
NN=SNJ3+6;
M=sparse(NN,NN);
snj=0;
b11s=zeros(1,S); b12s=b11s; b13s=b11s; b21s=b11s; b22s=b11s; b23s=b11s; b31s=b11s; b32s=b11s; b33s=b11s;
csnj=zeros(1,SNJ); b11snj=csnj*0; b12snj=csnj*0; b13snj=csnj*0; b21snj=csnj*0; b22snj=csnj*0; b23snj=csnj*0; b31snj=csnj*0; b32snj=csnj*0; b33snj=csnj*0;

for s=1:S
  if ismember(s,jds); Nsss=1:Ns(s); else; Nsss=-Nss(s):Nss(s); end
  for n=Nsss
    % Compute An,Bn,Cn for magnetized (only j==1)
    Anabb=zeros(1,2); Anab0=Anabb; Bnabb=Anabb; Bnab0=Anabb; Cnabb=Anabb; Cnab0=Anabb;
    if ~ismember(s,jds) && n==Nsss(1)  % first n only
      for iab=1:nrsab(s)
        as2=0.5*asab(iab,s)^2;
        Gamn=besseli(n,as2,1);
        Gamnp=(besseli(n+1,as2,1)+besseli(n-1,as2,1)-2*besseli(n,as2,1))/2;
        Anabb(iab)=4.0/Asab(iab,s)*Gamn/2.0;
        Anab0(iab)=Anabb(iab);
        Bnabb(iab)=4.0/Asab(iab,s)*Gamnp*asab(iab,s)/4.0;
        Bnab0(iab)=Bnabb(iab);
        Cnabb(iab)=4.0/Asab(iab,s)*(Gamn*n^2/as2/4-Gamnp*as2/2.0);
        Cnab0(iab)=Cnabb(iab);
        
        if imethod==1
          p11_b = (n*wcs(s)/kx+vdsx(s))*n*wcs(s)/kx*Anabb(iab)/vtpsab(iab,s)^2;
          p22_b = (Cnabb(iab)+1i*vdsy(s)*Bnabb(iab)/vtpsab(iab,s));
          p33_b = Anab0(iab)/2;
          b11s(s)=b11s(s)-rsab(iab,s)*wps2(s)*p11_b;
          b22s(s)=b22s(s)-rsab(iab,s)*wps2(s)*p22_b;
          b33s(s)=b33s(s)-rsab(iab,s)*wps2(s)*p33_b;
        end
      end
      % Store diagnostic An,Bn,Cn for n=0
      An_stored = Anabb;
      Bn_stored = Bnabb;
      Cn_stored = Cnabb;
      An0_stored = Anab0;
      Bn0_stored = Bnab0;
      Cn0_stored = Cnab0;
    end

    for j=1:J
      if ismember(s,jds)
        iab=n;
        tmp=rsab(iab,s)*wps2(s)*2*bzj(j)/(czj(j)*kvtsab(iab,s)+kz*vdsz(s)+kx*vdsx(s)-1i*nus(s));
        % unmagnetized p11..p33 (simplified, don't need all for comparison)
        b11snj(snj+1)=tmp;  % placeholder, real value computed below
      else
        for iab=1:nrsab(s)
          tmp=rsab(iab,s)*wps2(s)*bzj(j)/(czjj(j)*kz*vtzs(s)+kz*vdsz(s)+kx*vdsx(s)-1i*nus(s)+n*wcs(s));
          % magnetized p11 (main term for R-wave)
          p11=(n*wcs(s)/kx+vdsx(s))*(n*wcs(s)/kx*(n*wcs(s)+kx*vdsx(s)-1i*nus(s))*Anabb(iab)/vtpsab(iab,s)^2+Anab0(iab)*(n*wcs(s)/kx+vdsx(s))*kz*czjj(j)/vtzs(s));
          b11snj(snj+1)=b11snj(snj+1)+tmp*p11;
          b11s(s)=b11s(s)-tmp*p11;
        end
        % Store b11snj for the first species, first n, first j
        if s==1 && n==0 && j==1
          b11snj_first = b11snj(snj+1);
        end
      end
      snj=snj+1;
    end
  end
  
  if imethod==0
    b11s(s)=b11s(s)-wps2(s);
    b22s(s)=b22s(s)-wps2(s);
    b33s(s)=b33s(s)-wps2(s);
  else
    if ismember(s,jds)
      b11s(s)=b11s(s)-wps2(s);
      b22s(s)=b22s(s)-wps2(s);
      b33s(s)=b33s(s)-wps2(s);
    end
  end
end

% Store b11s..b33s for each species
for s=1:S
  b11s_out(s)=b11s(s); b12s_out(s)=b12s(s); b13s_out(s)=b13s(s);
  b21s_out(s)=b21s(s); b22s_out(s)=b22s(s); b23s_out(s)=b23s(s);
  b31s_out(s)=b31s(s); b32s_out(s)=b32s(s); b33s_out(s)=b33s(s);
end

% Build full M
% (simplified - just compute the final eigenvalues)
snj=0;
for s=1:S
  if ismember(s,jds); Nsss=1:Ns(s); else; Nsss=-Nss(s):Nss(s); end
  for n=Nsss
    Anabb_val=zeros(1,2); Anab0_val=Anabb_val; Bnabb_val=Anabb_val; Bnab0_val=Anabb_val; Cnabb_val=Anabb_val; Cnab0_val=Anabb_val;
    if ~ismember(s,jds)
      for iab=1:nrsab(s)
        as2=0.5*asab(iab,s)^2;
        Gamn=besseli(n,as2,1);
        Gamnp=(besseli(n+1,as2,1)+besseli(n-1,as2,1)-2*besseli(n,as2,1))/2;
        Anabb_val(iab)=4.0/Asab(iab,s)*Gamn/2.0;
        Anab0_val(iab)=Anabb_val(iab);
        Bnabb_val(iab)=4.0/Asab(iab,s)*Gamnp*asab(iab,s)/4.0;
        Bnab0_val(iab)=Bnabb_val(iab);
        Cnabb_val(iab)=4.0/Asab(iab,s)*(Gamn*n^2/as2/4-Gamnp*as2/2.0);
        Cnab0_val(iab)=Cnabb_val(iab);
      end
    end
    
    for j=1:J
      if ismember(s,jds)
        iab=n;
        kv2=kvtsab2(iab,s); kv=kvtsab(iab,s);
        cnj=czj(j)*kv+kz*vdsz(s)+kx*vdsx(s)-1i*nus(s);
        tmp=rsab(iab,s)*wps2(s)*2*bzj(j)/cnj;
        p11 = -1i*nus(s)*((kx*vtpsab(iab,s))^2*czj(j)^2+kx*vdsx(s)*kv*czj(j)+0.5*(kz*vtzs(s))^2)/kv2+...
          (k*kx*vtpsab(iab,s)^2)^2/kv^3*czj(j)^3+...
          2*k^2*kx*vtpsab(iab,s)^2/kv2*vdsx(s)*czj(j)^2+...
          (0.5*vtpsab(iab,s)^2*k^2*kz^2*vtzs(s)^2/kv^3+k^2*vdsx(s)^2/kv+...
          (lmdTab(iab,s)-1)*kx^2*kz^2*vtpsab(iab,s)^4/kv^3)*czj(j)+...
          (lmdTab(iab,s)-1)*kx*kz^2/kv2*vtpsab(iab,s)^2*vdsx(s);
        p22 = -0.5*1i*nus(s)+(0.5*vtpsab(iab,s)^2+vdsy(s)^2)*k^2/kv*czj(j);
        p33 = -1i*nus(s)*(kz^2*vtzs(s)^2*czj(j)^2+kz*vdsz(s)*kv*czj(j)+0.5*kx^2*vtpsab(iab,s)^2)/kv2+...
          k^2*kz^2*vtzs(s)^4/kv^3*czj(j)^3+2*k^2*kz*vtzs(s)^2*vdsz(s)/kv2*czj(j)^2+...
          (k^2*vdsz(s)^2*kv2+0.5*k^2*kx^2*vtzs(s)^2*vtpsab(iab,s)^2-...
          (lmdTab(iab,s)-1)*kx^2*kz^2*vtzs(s)^2*vtpsab(iab,s)^2)/kv^3*czj(j)-...
          (lmdTab(iab,s)-1)*kx^2*kz*vtpsab(iab,s)^2*vdsz(s)/kv2;
        b11snj(snj+1)=tmp*p11; b22snj(snj+1)=tmp*p22; b33snj(snj+1)=tmp*p33;
      else
        for iab=1:nrsab(s)
          cnj=czjj(j)*kz*vtzs(s)+kz*vdsz(s)+kx*vdsx(s)-1i*nus(s)+n*wcs(s);
          tmp=rsab(iab,s)*wps2(s)*bzj(j)/cnj;
          p11=(n*wcs(s)/kx+vdsx(s))*(n*wcs(s)/kx*(n*wcs(s)+kx*vdsx(s)-1i*nus(s))*Anabb_val(iab)/vtpsab(iab,s)^2+Anab0_val(iab)*(n*wcs(s)/kx+vdsx(s))*kz*czjj(j)/vtzs(s));
          p22=vdsy(s)*n*wcs(s)*(-1i*vtpsab(iab,s)*Bnabb_val(iab)+vdsy(s)*Anabb_val(iab))/vtpsab(iab,s)^2+...
            vdsy(s)*(-1i*vtpsab(iab,s)*Bnab0_val(iab)+vdsy(s)*Anab0_val(iab))/vtzs(s)*kz*czjj(j)+...
            (n*wcs(s)-1i*nus(s))*(Cnabb_val(iab)+1i*vdsy(s)*Bnabb_val(iab)/vtpsab(iab,s))+...
            vtpsab(iab,s)/vtzs(s)*(vtpsab(iab,s)*Cnab0_val(iab)+1i*vdsy(s)*Bnab0_val(iab))*kz*czjj(j);
          p33=(n*wcs(s)*(vtzs(s)^2*czjj(j)+vtzs(s)*vdsz(s))*Anabb_val(iab)/vtpsab(iab,s)^2+...
            Anab0_val(iab)*czjj(j)*(czjj(j)*kz*vtzs(s)+(kz*vdsz(s)-1i*nus(s))))*(czjj(j)+vdsz(s)/vtzs(s));
          b11snj(snj+1)=b11snj(snj+1)+tmp*p11;
          b22snj(snj+1)=b22snj(snj+1)+tmp*p22;
          b33snj(snj+1)=b33snj(snj+1)+tmp*p33;
        end
      end
      snj=snj+1;
    end
  end
end

% --- Save results ---
% Only save key diagnostic fields, not the full matrix
b11s_0 = b11s; b22s_0 = b22s; b33s_0 = b33s;
k_val = k; kx_val = kx; kz_val = kz;

% Compute the eigenvalues to export for comparison
for snj=1:SNJ
  jjx=snj+0*SNJ1; jjy=snj+1*SNJ1; jjz=snj+2*SNJ1;
  M=M+sparse(jjx,jjx,csnj(snj),NN,NN)+...
    sparse(jjx,SNJ3+1,b11snj(snj),NN,NN)+...
    sparse(jjx,SNJ3+2,b12snj(snj),NN,NN)+...
    sparse(jjx,SNJ3+3,b13snj(snj),NN,NN)+...
    sparse(jjy,jjy,csnj(snj),NN,NN)+...
    sparse(jjy,SNJ3+1,b21snj(snj),NN,NN)+...
    sparse(jjy,SNJ3+2,b22snj(snj),NN,NN)+...
    sparse(jjy,SNJ3+3,b23snj(snj),NN,NN)+...
    sparse(jjz,jjz,csnj(snj),NN,NN)+...
    sparse(jjz,SNJ3+1,b31snj(snj),NN,NN)+...
    sparse(jjz,SNJ3+2,b32snj(snj),NN,NN)+...
    sparse(jjz,SNJ3+3,b33snj(snj),NN,NN);
end

% E(J) coupling
tp=-1;
jj=(0*SNJ1+1):(1*SNJ1); ii=0.*jj+SNJ3+1; M=M+sparse(ii,jj,tp,NN,NN);
jj=(1*SNJ1+1):(2*SNJ1); ii=0.*jj+SNJ3+2; M=M+sparse(ii,jj,tp,NN,NN);
jj=(2*SNJ1+1):(3*SNJ1); ii=0.*jj+SNJ3+3; M=M+sparse(ii,jj,tp,NN,NN);

% Per-species J terms
for s=1:S
  M=M+sparse(1*SNJ1-S+s,SNJ3+1,b11s(s),NN,NN)+sparse(1*SNJ1-S+s,SNJ3+2,b12s(s),NN,NN)+sparse(1*SNJ1-S+s,SNJ3+3,b13s(s),NN,NN);
  M=M+sparse(2*SNJ1-S+s,SNJ3+1,b21s(s),NN,NN)+sparse(2*SNJ1-S+s,SNJ3+2,b22s(s),NN,NN)+sparse(2*SNJ1-S+s,SNJ3+3,b23s(s),NN,NN);
  M=M+sparse(3*SNJ1-S+s,SNJ3+1,b31s(s),NN,NN)+sparse(3*SNJ1-S+s,SNJ3+2,b32s(s),NN,NN)+sparse(3*SNJ1-S+s,SNJ3+3,b33s(s),NN,NN);
end

% E(B) and B(E) couplings
M=M+sparse(SNJ3+1,SNJ3+5,c2*kz,NN,NN)+sparse(SNJ3+2,SNJ3+4,-c2*kz,NN,NN)+...
  sparse(SNJ3+2,SNJ3+6,c2*kx,NN,NN)+sparse(SNJ3+3,SNJ3+5,-c2*kx,NN,NN);
M=M+sparse(SNJ3+4,SNJ3+2,-kz,NN,NN)+sparse(SNJ3+5,SNJ3+1,kz,NN,NN)+...
  sparse(SNJ3+5,SNJ3+3,-kx,NN,NN)+sparse(SNJ3+6,SNJ3+2,kx,NN,NN);

% Solve eigenvalues
d=eig(full(M));
[wi,ind]=sort(imag(d),'descend');
omega=d(ind);
wn=abs(wcs(1));

fprintf('MATLAB eigenvalues (top 5):\n');
for i=1:min(5,length(omega))
  fprintf('  %d: wr/wn=%.4f, wi/wn=%.4e\n', i, real(omega(i))/wn, imag(omega(i))/wn);
end

% Export key variables
save('exports_coldplasma.mat', ...
  'S','iem','B0','N','J','imethod','wn','kn',...
  'wps','wcs','vtzs','vtps','qs','ms','ns0','Tzs','Tps',...
  'rsab','Asab','nrsab','Tpsab','vtpsab','rhocsab','lmdTab','bsab',...
  'bzj','czj','czjj',...
  'csnj','b11snj','b22snj','b33snj',...
  'b11s','b22s','b33s','b11s_0','b22s_0','b33s_0',...
  'b12s','b13s','b21s','b23s','b31s','b32s',...
  'An_stored','Bn_stored','Cn_stored','An0_stored','Bn0_stored','Cn0_stored',...
  'k_val','kx_val','kz_val',...
  'ids0','ids1','ids2',...
  'Ns','Nss','SNJ','SNJ1','SNJ3','NN',...
  'omega','wn',...
  'c_first','c_bare_first','czj_first','czjj_first','bzj_first');

fprintf('Exported to exports_coldplasma.mat\n');
