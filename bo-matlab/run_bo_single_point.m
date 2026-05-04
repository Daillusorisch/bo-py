% run_bo_single_point.m
% Run the full BO code at a single (k, theta) point for Muschietti17.
% Modify bo_setup and bo.in, then run kernel.

% Setup Muschietti17 normalized units
c2 = 300^2;
epsilon0 = 1.0;
mu0 = 1/(c2*epsilon0);
kB = 1.0;
qe = 1.0;
mp = 1.0;
me = 1/900;
munit = mp;

% Override setup
iem = 1;
sp = 0;
N = 3;
J = 8;
S = 3;
B0 = 1.0;

% Species (from Muschietti17 bo.in)
qs0 = [1.0, 1.0, -1.0];
ms0 = [1.0, 1.0, 1.1111e-3];
ns0 = [0.8, 0.2, 1.0];
Tzs0 = [0.111, 0.111, 0.010];
Tps0 = [0.111, 0.111, 0.010];
alphas_s = [1.0, 1.0, 1.0];
Deltas_s = [1.0, 1.0, 1.0];
vdsz0 = [0, 0, 0];
vdsx0 = [-8.333e-3, 3.333e-2, 0];
vdsy0 = [0, 0, 0];
vdsr0 = [0, 0, 0];
nus0 = [0, 0, 0];
imus = [0, 0, 1];

% Initialize (from bo_initialize.m)
for s=1:S
  qs(s)=qs0(s)*qe; ms(s)=ms0(s)*munit; ns(s)=ns0(s);
  Tzs(s)=Tzs0(s)*qe/kB; Tps(s)=Tps0(s)*qe/kB;
  vdsz(s)=vdsz0(s)*sqrt(c2); vdsx(s)=vdsx0(s)*sqrt(c2);
  vdsy(s)=vdsy0(s)*sqrt(c2); vdsr(s)=vdsr0(s)*sqrt(c2); nus(s)=nus0(s);
  if alphas_s(s)==1 || Deltas_s(s)==1
    rsab(1,s)=1; rsab(2,s)=0; nrsab(s)=1;
  else
    rsab(1,s)=(1-alphas_s(s)*Deltas_s(s))/(1-alphas_s(s));
    rsab(2,s)=alphas_s(s)*(Deltas_s(s)-1)/(1-alphas_s(s));
    nrsab(s)=2;
  end
end
wps=sqrt(ns0.*qs.^2./(ms.*epsilon0)); wcs=B0*qs./ms; wps2=wps.^2;
vtzs=sqrt(2*kB*Tzs./ms); vtps=sqrt(2*kB*Tps./ms);

for s=1:S
  Tpsab(1,s)=Tps(s); Tpsab(2,s)=alphas_s(s)*Tps(s);
  vtpsab(1,s)=sqrt(2*kB*Tpsab(1,s)/ms(s));
  vtpsab(2,s)=sqrt(2*kB*Tpsab(2,s)/ms(s));
  rhocsab(1,s)=sqrt(kB*Tpsab(1,s)/ms(s))/wcs(s);
  rhocsab(2,s)=sqrt(kB*Tpsab(2,s)/ms(s))/wcs(s);
  bsab(1,s)=vdsr(s)/vtpsab(1,s); bsab(2,s)=vdsr(s)/vtpsab(2,s);
  Asab(1,s)=exp(-bsab(1,s)^2)+sqrt(pi)*bsab(1,s)*erfc(-bsab(1,s));
  Asab(2,s)=exp(-bsab(2,s)^2)+sqrt(pi)*bsab(2,s)*erfc(-bsab(2,s));
end
lmdTab=[Tzs./Tpsab(1,:); Tzs./Tpsab(2,:)];

% Normalization
wn = abs(wcs(1));
wpi = sqrt(wps2(1)+wps2(2));
kn = wpi/sqrt(c2);

% J-pole
J=8;
bzj(1)=-0.017340112270401-0.046306439626294i; bzj(2)=-0.739917811220052+0.839518284620274i;
bzj(3)=5.840632105105495+0.953602751322040i; bzj(4)=-5.583374181615043-11.208550459628098i;
bzj(5:8)=conj(bzj(1:4));
czj(1)=2.237687725134293-1.625941024120362i; czj(2)=1.465234091939142-1.789620299603315i;
czj(3)=0.839253966367922-1.891995211531426i; czj(4)=0.273936218055381-1.941787037576095i;
czj(5:8)=-conj(czj(1:4));

jds=find(imus==0);
Ns_arr=(2*N+1)+0.*(1:S); Ns_arr(jds)=nrsab(jds); Nss=floor((Ns_arr-1)/2);

% Test at theta=50, k/kn=10
theta_val = 50; k_norm = 10;
k = k_norm * kn;
theta_rad = theta_val * pi / 180;
kz = cos(theta_rad) * k;
kx = sin(theta_rad) * k;

fprintf('Test: k/kn=%.1f, theta=%.0f deg\n', k_norm, theta_val);
fprintf('  kx=%.6e, kz=%.6e, k=%.6e\n', kx, kz, k);
fprintf('  wn=%.6e, kn=%.6e\n', wn, kn);

% Run matrix builder (from bo_em3d_matrix.m)
if kx==0, kx=1e-30; end
k_val = sqrt(kz^2+kx^2);
asab = kx*rhocsab*sqrt(2);

kvtsab2=[(kx.*vtpsab(1,:)).^2+(kz.*vtzs).^2; (kx.*vtpsab(2,:)).^2+(kz.*vtzs).^2];
kvtsab=sqrt(kvtsab2);

SNJ=sum(Ns_arr)*J; SNJ1=SNJ+S; SNJ3=3*SNJ1; NN=SNJ3+6;
M=sparse(NN,NN);
if kz<0, czjj=-czj; else, czjj=czj; end

snj=0; csnj=zeros(1,SNJ);
b11snj=zeros(1,SNJ);b12snj=b11snj;b13snj=b11snj;b21snj=b11snj;b22snj=b11snj;b23snj=b11snj;b31snj=b11snj;b32snj=b11snj;b33snj=b11snj;
b11s_m=zeros(1,S);b12s_m=b11s_m;b13s_m=b11s_m;b21s_m=b11s_m;b22s_m=b11s_m;b23s_m=b11s_m;b31s_m=b11s_m;b32s_m=b11s_m;b33s_m=b11s_m;

imethod=1;
for s=1:S
 if ismember(s,jds), Nsss=1:Ns_arr(s); else, Nsss=-Nss(s):Nss(s); end
 for n=Nsss
  for j=1:J
   snj=snj+1;
   if ismember(s,jds)
    iab=n; cnj=czj(j)*kvtsab(iab,s)+kz*vdsz(s)+kx*vdsx(s)-1i*nus(s); csnj(snj)=cnj;
    tmp=rsab(iab,s)*wps2(s)*2*bzj(j)/cnj;
    b11snj(snj)=tmp;b22snj(snj)=tmp;b33snj(snj)=tmp;
   else
    cnj=czjj(j)*kz*vtzs(s)+kz*vdsz(s)+kx*vdsx(s)-1i*nus(s)+n*wcs(s); csnj(snj)=cnj;
    for iab=1:nrsab(s)
     as2=0.5*asab(iab,s)^2;
     gamn=besseli(n,as2,1);
     gamnp=(besseli(n+1,as2,1)+besseli(n-1,as2,1)-2*besseli(n,as2,1))/2;
     An=4.0/Asab(iab,s)*gamn/2.0; Bn=4.0/Asab(iab,s)*gamnp*asab(iab,s)/4.0;
     Cn=4.0/Asab(iab,s)*(gamn*n^2/as2/4-gamnp*as2/2.0);
     tmp=rsab(iab,s)*wps2(s)*bzj(j)/cnj;
     nw=n*wcs(s); nk=nw/kx;
     p11=(nk+vdsx(s))*(nk*(nw+kx*vdsx(s)-1i*nus(s))*An/vtpsab(iab,s)^2+An*(nk+vdsx(s))*kz*czjj(j)/vtzs(s));
     p22=vdsy(s)*nw*(-1i*vtpsab(iab,s)*Bn+vdsy(s)*An)/vtpsab(iab,s)^2+vdsy(s)*(-1i*vtpsab(iab,s)*Bn+vdsy(s)*An)/vtzs(s)*kz*czjj(j)+(nw-1i*nus(s))*(Cn+1i*vdsy(s)*Bn/vtpsab(iab,s))+vtpsab(iab,s)/vtzs(s)*(vtpsab(iab,s)*Cn+1i*vdsy(s)*Bn)*kz*czjj(j);
     p33=(nw*(vtzs(s)^2*czjj(j)+vtzs(s)*vdsz(s))*An/vtpsab(iab,s)^2+An*czjj(j)*(czjj(j)*kz*vtzs(s)+(kz*vdsz(s)-1i*nus(s))))*(czjj(j)+vdsz(s)/vtzs(s));
     b11snj(snj)=b11snj(snj)+tmp*p11;b22snj(snj)=b22snj(snj)+tmp*p22;b33snj(snj)=b33snj(snj)+tmp*p33;
     if imethod==1
      p11b=(nw/kx+vdsx(s))*nw/kx*An/vtpsab(iab,s)^2;
      p22b=Cn+1i*vdsy(s)*Bn/vtpsab(iab,s);
      p33b=An/2;
      b11s_m(s)=b11s_m(s)-rsab(iab,s)*wps2(s)*p11b;
      b22s_m(s)=b22s_m(s)-rsab(iab,s)*wps2(s)*p22b;
      b33s_m(s)=b33s_m(s)-rsab(iab,s)*wps2(s)*p33b;
     end
    end
   end
  end
 end
 if imethod==0
  b11s_m(s)=b11s_m(s)-wps2(s);b22s_m(s)=b22s_m(s)-wps2(s);b33s_m(s)=b33s_m(s)-wps2(s);
 elseif ismember(s,jds)
  b11s_m(s)=b11s_m(s)-wps2(s);b22s_m(s)=b22s_m(s)-wps2(s);b33s_m(s)=b33s_m(s)-wps2(s);
 end
end

% Assemble M
for idx=1:SNJ
 jjx=idx;jjy=idx+SNJ1;jjz=idx+2*SNJ1;
 M(jjx,jjx)=csnj(idx);M(jjx,SNJ3+1)=b11snj(idx);M(jjx,SNJ3+2)=b12snj(idx);M(jjx,SNJ3+3)=b13snj(idx);
 M(jjy,jjy)=csnj(idx);M(jjy,SNJ3+1)=b21snj(idx);M(jjy,SNJ3+2)=b22snj(idx);M(jjy,SNJ3+3)=b23snj(idx);
 M(jjz,jjz)=csnj(idx);M(jjz,SNJ3+1)=b31snj(idx);M(jjz,SNJ3+2)=b32snj(idx);M(jjz,SNJ3+3)=b33snj(idx);
end
tp=-1;
M(SNJ3+1,1:SNJ1)=tp;M(SNJ3+2,(SNJ1+1):(2*SNJ1))=tp;M(SNJ3+3,(2*SNJ1+1):(3*SNJ1))=tp;
for s=1:S
 M(SNJ1-S+s,SNJ3+1)=b11s_m(s);M(SNJ1-S+s,SNJ3+2)=b12s_m(s);M(SNJ1-S+s,SNJ3+3)=b13s_m(s);
 M(2*SNJ1-S+s,SNJ3+1)=b21s_m(s);M(2*SNJ1-S+s,SNJ3+2)=b22s_m(s);M(2*SNJ1-S+s,SNJ3+3)=b23s_m(s);
 M(3*SNJ1-S+s,SNJ3+1)=b31s_m(s);M(3*SNJ1-S+s,SNJ3+2)=b32s_m(s);M(3*SNJ1-S+s,SNJ3+3)=b33s_m(s);
end
M(SNJ3+1,SNJ3+5)=c2*kz;M(SNJ3+2,SNJ3+4)=-c2*kz;M(SNJ3+2,SNJ3+6)=c2*kx;M(SNJ3+3,SNJ3+5)=-c2*kx;
M(SNJ3+4,SNJ3+2)=-kz;M(SNJ3+5,SNJ3+1)=kz;M(SNJ3+5,SNJ3+3)=-kx;M(SNJ3+6,SNJ3+2)=kx;

omega=eig(full(M));
[~,idx]=sort(imag(omega),'descend');omega=omega(idx);
fprintf('Eigenvalues:\n');
for i=1:min(8,length(omega))
 fprintf('  %d: wr/wn=%.6f, wi/wn=%.6e\n',i,real(omega(i))/wn,imag(omega(i))/wn);
end
gr=omega(imag(omega)>1e-4);
fprintf('Growing: %d\n',length(gr));
for i=1:min(5,length(gr))
 fprintf('  wr/wn=%.6f, wi/wn=%.6e\n',real(gr(i))/wn,imag(gr(i))/wn);
end
