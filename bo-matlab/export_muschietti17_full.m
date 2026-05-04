% export_muschietti17_full2.m — complete matrix with ALL cross-coupling terms
clear; clc;
c2=300^2; eps0=1.0; mu0=1/(c2*eps0); kB=1.0; qe=1.0; mp=1.0;
S=3; iem=1; B0=1.0; N=3; J=8; im=1;
qs0=[1.0,1.0,-1.0]; ms0=[1.0,1.0,1.1111e-3];
ns0=[0.8,0.2,1.0]; Tzs0=[0.111,0.111,0.010]; Tps0=[0.111,0.111,0.010];
al=[1,1,1]; Dl=[1,1,1];
vdz0=[0,0,0]; vdx0=[-8.333e-3,3.333e-2,0]; vdy0=[0,0,0]; vdr0=[0,0,0]; nu0=[0,0,0];
imus=[0,0,1];

munit=mp; qs=qs0*qe; ms=ms0*munit;
Tzs=Tzs0*qe/kB; Tps=Tps0*qe/kB;
vdz=vdz0*sqrt(c2); vdx=vdx0*sqrt(c2); vdy=vdy0*sqrt(c2); vdr=vdr0*sqrt(c2); nu=nu0;
for s=1:S
 if al(s)==1||Dl(s)==1; rsab(1,s)=1;rsab(2,s)=0;nrsab(s)=1;
 else; rsab(1,s)=(1-al(s)*Dl(s))/(1-al(s));rsab(2,s)=al(s)*(Dl(s)-1)/(1-al(s));nrsab(s)=2; end
end
vtz=sqrt(2*kB*Tzs./ms); vtp=sqrt(2*kB*Tps./ms);
wp=sqrt(ns0.*qs.^2./ms/eps0); wc=B0*qs./ms; wp2=wp.^2;
for s=1:S
 Tpsab(1,s)=Tps(s);Tpsab(2,s)=al(s)*Tps(s);
 vtpsab(1,s)=sqrt(2*kB*Tpsab(1,s)/ms(s));vtpsab(2,s)=sqrt(2*kB*Tpsab(2,s)/ms(s));
 rhocsab(1,s)=sqrt(kB*Tpsab(1,s)/ms(s))/wc(s);rhocsab(2,s)=sqrt(kB*Tpsab(2,s)/ms(s))/wc(s);
 bsab(1,s)=vdr(s)/vtpsab(1,s);bsab(2,s)=vdr(s)/vtpsab(2,s);
 Asab(1,s)=exp(-bsab(1,s)^2)+sqrt(pi)*bsab(1,s)*erfc(-bsab(1,s));
 Asab(2,s)=exp(-bsab(2,s)^2)+sqrt(pi)*bsab(2,s)*erfc(-bsab(2,s));
end
lmdT=[Tzs./Tpsab(1,:);Tzs./Tpsab(2,:)];

bzj=[-0.017340112270401-0.046306439626294i,-0.739917811220052+0.839518284620274i,5.840632105105495+0.953602751322040i,-5.583374181615043-11.208550459628098i];bzj=[bzj,conj(bzj)];
czj=[2.237687725134293-1.625941024120362i,1.465234091939142-1.789620299603315i,0.839253966367922-1.891995211531426i,0.273936218055381-1.941787037576095i];czj=[czj,-conj(czj)];

wpi=sqrt(wp2(1)+wp2(2));wn=abs(wc(1));kn=wpi/sqrt(c2);
theta=50;knorm=10;tr=theta*pi/180;
kz=cos(tr)*knorm*kn;kx=sin(tr)*knorm*kn;k=sqrt(kz^2+kx^2);
jds=find(imus==0);Ns=zeros(1,S);Nss=zeros(1,S);
for s=1:S; if ismember(s,jds);Ns(s)=nrsab(s);else;Ns(s)=2*N+1;Nss(s)=N;end;end
SNJ=sum(Ns)*J;SNJ1=SNJ+S;SNJ3=3*SNJ1;NN=SNJ3+6;
if kz<0;czjj=-czj;else;czjj=czj;end
kv2=zeros(2,S);kv=zeros(2,S);
for s=1:S;kv2(1,s)=(kx*vtpsab(1,s))^2+(kz*vtz(s))^2;kv2(2,s)=(kx*vtpsab(2,s))^2+(kz*vtz(s))^2;kv(1,s)=sqrt(kv2(1,s));kv(2,s)=sqrt(kv2(2,s));end
as=kx*rhocsab*sqrt(2);

M=sparse(NN,NN);
cs=zeros(1,SNJ);b11=zeros(1,SNJ);b12=zeros(1,SNJ);b13=zeros(1,SNJ);b21=zeros(1,SNJ);b22=zeros(1,SNJ);b23=zeros(1,SNJ);b31=zeros(1,SNJ);b32=zeros(1,SNJ);b33=zeros(1,SNJ);
b11s=zeros(1,S);b12s=b11s;b13s=b11s;b21s=b11s;b22s=b11s;b23s=b11s;b31s=b11s;b32s=b11s;b33s=b11s;
snj=0;
for s=1:S
 if ismember(s,jds);nit=1:Ns(s);else;nit=-Nss(s):Nss(s);end
 nL=length(nit);Av=zeros(2,nL);Bv=zeros(2,nL);Cv=zeros(2,nL);A0v=zeros(2,nL);B0v=zeros(2,nL);C0v=zeros(2,nL);
 if ~ismember(s,jds)&&vdr(s)==0
  for iab=1:nrsab(s); for ni=1:nL
    nv=nit(ni);as2=0.5*as(iab,s)^2;
    gm=besseli(nv,as2,1);gmp=(besseli(nv+1,as2,1)+besseli(nv-1,as2,1)-2*besseli(nv,as2,1))/2;
    Av(iab,ni)=4.0/Asab(iab,s)*gm/2.0;Bv(iab,ni)=4.0/Asab(iab,s)*gmp*as(iab,s)/4.0;Cv(iab,ni)=4.0/Asab(iab,s)*(gm*nv^2/as2/4-gmp*as2/2.0);
    A0v(iab,ni)=Av(iab,ni);B0v(iab,ni)=Bv(iab,ni);C0v(iab,ni)=Cv(iab,ni);
    if im==1
     nw=nv*wc(s);nk=nw/kx;vtp_v=vtpsab(iab,s);
     p11b=(nk+vdx(s))*nk*Av(iab,ni)/vtp_v^2;
     p22b=Cv(iab,ni)+1i*vdy(s)*Bv(iab,ni)/vtp_v;
     p33b=A0v(iab,ni)/2;
     b11s(s)=b11s(s)-rsab(iab,s)*wp2(s)*p11b;
     b22s(s)=b22s(s)-rsab(iab,s)*wp2(s)*p22b;
     b33s(s)=b33s(s)-rsab(iab,s)*wp2(s)*p33b;
    end
  end;end
 end
 ni=1;
 for nv=nit
  for j=1:J
   snj=snj+1;
   if ismember(s,jds)
    iab=nv;
    cnj=czj(j)*kv(iab,s)+kz*vdz(s)+kx*vdx(s)-1i*nu(s);cs(snj)=cnj;
    tmp=rsab(iab,s)*wp2(s)*2*bzj(j)/cnj;
    p11=-1i*nu(s)*((kx*vtpsab(iab,s))^2*czj(j)^2+kx*vdx(s)*kv(iab,s)*czj(j)+0.5*(kz*vtz(s))^2)/kv2(iab,s)+(k*kx*vtpsab(iab,s)^2)^2/kv(iab,s)^3*czj(j)^3+2*k^2*kx*vtpsab(iab,s)^2/kv2(iab,s)*vdx(s)*czj(j)^2+(0.5*vtpsab(iab,s)^2*k^2*kz^2*vtz(s)^2/kv(iab,s)^3+k^2*vdx(s)^2/kv(iab,s)+(lmdT(iab,s)-1)*kx^2*kz^2*vtpsab(iab,s)^4/kv(iab,s)^3)*czj(j)+(lmdT(iab,s)-1)*kx*kz^2/kv2(iab,s)*vtpsab(iab,s)^2*vdx(s);
    p12=vdy(s)*(k^2*kx*vtpsab(iab,s)^2*czj(j)^2+k^2*vdx(s)*kv(iab,s)*czj(j)+0.5*(lmdT(iab,s)-1)*kx*kz^2*vtpsab(iab,s)^2)/kv2(iab,s);
    p21=vdy(s)*(-1i*nu(s)*kx*kv(iab,s)*czj(j)+k^2*kx*vtpsab(iab,s)^2*czj(j)^2+k^2*vdx(s)*kv(iab,s)*czj(j)+0.5*(lmdT(iab,s)-1)*kx*kz^2*vtpsab(iab,s)^2)/kv2(iab,s);
    p22=-0.5*1i*nu(s)+(0.5*vtpsab(iab,s)^2+vdy(s)^2)*k^2/kv(iab,s)*czj(j);
    p13=-1i*nu(s)*kz*(kx*vtpsab(iab,s)^2*czj(j)^2+vdx(s)*kv(iab,s)*czj(j)-0.5*kx*vtpsab(iab,s)^2)/kv2(iab,s)+k^2*kx*kz*vtz(s)^2*vtpsab(iab,s)^2/kv(iab,s)^3*czj(j)^3+k^2*(kx*vtpsab(iab,s)^2*vdz(s)+kz*vtz(s)^2*vdx(s))/kv2(iab,s)*czj(j)^2+(k^2*vdx(s)*vdz(s)*kv2(iab,s)-0.5*k^2*kx*kz*vtz(s)^2*vtpsab(iab,s)^2-0.5*(lmdT(iab,s)-1)*(kx^2*vtpsab(iab,s)^2-kz^2*vtz(s)^2)*kx*kz*vtpsab(iab,s)^2)/kv(iab,s)^3*czj(j)+0.5*(lmdT(iab,s)-1)*kx*kz*vtpsab(iab,s)^2*(kz*vdz(s)-kx*vdx(s))/kv2(iab,s);
    p31=-1i*nu(s)*kx*(kz*vtz(s)^2*czj(j)^2+vdz(s)*kv(iab,s)*czj(j)-0.5*kz*vtz(s)^2)/kv2(iab,s)+k^2*kx*kz*vtz(s)^2*vtpsab(iab,s)^2/kv(iab,s)^3*czj(j)^3+k^2*(kx*vtpsab(iab,s)^2*vdz(s)+kz*vtz(s)^2*vdx(s))/kv2(iab,s)*czj(j)^2+(k^2*vdx(s)*vdz(s)*kv2(iab,s)-0.5*k^2*kx*kz*vtz(s)^2*vtpsab(iab,s)^2-0.5*(lmdT(iab,s)-1)*(kx^2*vtpsab(iab,s)^2-kz^2*vtz(s)^2)*kx*kz*vtpsab(iab,s)^2)/kv(iab,s)^3*czj(j)+0.5*(lmdT(iab,s)-1)*kx*kz*vtpsab(iab,s)^2*(kz*vdz(s)-kx*vdx(s))/kv2(iab,s);
    p23=vdy(s)*(-1i*nu(s)*kz/kv(iab,s)*czj(j)+(k^2*kz*vtz(s)^2*czj(j)^2+k^2*vdz(s)*kv(iab,s)*czj(j)-0.5*(lmdT(iab,s)-1)*kx^2*kz*vtpsab(iab,s)^2)/kv2(iab,s));
    p32=vdy(s)*((k^2*kz*vtz(s)^2*czj(j)^2+k^2*vdz(s)*kv(iab,s)*czj(j)-0.5*(lmdT(iab,s)-1)*kx^2*kz*vtpsab(iab,s)^2)/kv2(iab,s));
    p33=-1i*nu(s)*(kz^2*vtz(s)^2*czj(j)^2+kz*vdz(s)*kv(iab,s)*czj(j)+0.5*kx^2*vtpsab(iab,s)^2)/kv2(iab,s)+k^2*kz^2*vtz(s)^4/kv(iab,s)^3*czj(j)^3+2*k^2*kz*vtz(s)^2*vdz(s)/kv2(iab,s)*czj(j)^2+(k^2*vdz(s)^2*kv2(iab,s)+0.5*k^2*kx^2*vtz(s)^2*vtpsab(iab,s)^2-(lmdT(iab,s)-1)*kx^2*kz^2*vtz(s)^2*vtpsab(iab,s)^2)/kv(iab,s)^3*czj(j)-(lmdT(iab,s)-1)*kx^2*kz*vtpsab(iab,s)^2*vdz(s)/kv2(iab,s);
    b11(snj)=tmp*p11;b12(snj)=tmp*p12;b13(snj)=tmp*p13;b21(snj)=tmp*p21;b22(snj)=tmp*p22;b23(snj)=tmp*p23;b31(snj)=tmp*p31;b32(snj)=tmp*p32;b33(snj)=tmp*p33;
   else
    cnj=czjj(j)*kz*vtz(s)+kz*vdz(s)+kx*vdx(s)-1i*nu(s)+nv*wc(s);cs(snj)=cnj;
    for iab=1:nrsab(s)
     tmp=rsab(iab,s)*wp2(s)*bzj(j)/cnj;
     nw=nv*wc(s);nk=nw/kx;vtp_v=vtpsab(iab,s);
     A=Av(iab,ni);B=Bv(iab,ni);C=Cv(iab,ni);A0=A0v(iab,ni);B0=B0v(iab,ni);C0=C0v(iab,ni);
     p11=(nk+vdx(s))*(nk*(nw+kx*vdx(s)-1i*nu(s))*A/vtp_v^2+A0*(nk+vdx(s))*kz*czjj(j)/vtz(s));
     p12=(nk+vdx(s))*(vdy(s)*(nw*A/vtp_v^2+A0*kz*czjj(j)/vtz(s))+1i*((nw-1i*nu(s))*B/vtp_v+B0*vtp_v/vtz(s)*kz*czjj(j)));
     p21=nk*(nw+kx*vdx(s)-1i*nu(s))*(-1i*vtp_v*B+vdy(s)*A)/vtp_v^2+(nk+vdx(s))/vtz(s)*(-1i*vtp_v*B0+vdy(s)*A0)*kz*czjj(j);
     p22=vdy(s)*nw*(-1i*vtp_v*B+vdy(s)*A)/vtp_v^2+vdy(s)*(-1i*vtp_v*B0+vdy(s)*A0)/vtz(s)*kz*czjj(j)+(nw-1i*nu(s))*(C+1i*vdy(s)*B/vtp_v)+vtp_v/vtz(s)*(vtp_v*C0+1i*vdy(s)*B0)*kz*czjj(j);
     p13=(nk+vdx(s))*(nw*(czjj(j)*vtz(s)+vdz(s))*A/vtp_v^2+A0*(kz*czjj(j)^2+(kz*vdz(s)-1i*nu(s))/vtz(s)*czjj(j)));
     p31=nk*(nw+kx*vdx(s)-1i*nu(s))*(czjj(j)*vtz(s)+vdz(s))*A/vtp_v^2+A0*(nk+vdx(s))*(czjj(j)+vdz(s)/vtz(s))*kz*czjj(j);
     p23=(vdy(s)*A-1i*vtp_v*B)*(czjj(j)*vtz(s)+vdz(s))*nw/vtp_v^2+(vdy(s)*A0-1i*vtp_v*B0)*(kz*czjj(j)+(kz*vdz(s)-1i*nu(s))/vtz(s))*czjj(j);
     p32=vdy(s)*(nw*A*czjj(j)*vtz(s)/vtp_v^2+A0*kz*czjj(j)^2)+vdy(s)*vdz(s)*(nw*A/vtp_v^2+A0*kz*czjj(j)/vtz(s))+1i*((nw-1i*nu(s))*B*vtz(s)/vtp_v+B0*kz*vtp_v*czjj(j))*(czjj(j)+vdz(s)/vtz(s));
     p33=(nw*(vtz(s)^2*czjj(j)+vtz(s)*vdz(s))*A/vtp_v^2+A0*czjj(j)*(czjj(j)*kz*vtz(s)+(kz*vdz(s)-1i*nu(s))))*(czjj(j)+vdz(s)/vtz(s));
     b11(snj)=b11(snj)+tmp*p11;b12(snj)=b12(snj)+tmp*p12;b13(snj)=b13(snj)+tmp*p13;b21(snj)=b21(snj)+tmp*p21;b22(snj)=b22(snj)+tmp*p22;b23(snj)=b23(snj)+tmp*p23;b31(snj)=b31(snj)+tmp*p31;b32(snj)=b32(snj)+tmp*p32;b33(snj)=b33(snj)+tmp*p33;
    end
   end
  end
  ni=ni+1;
 end
 if im==0;for fn={'b11s','b22s','b33s'};eval([fn{1} '(s)=' fn{1} '(s)-wp2(s);']);end
 elseif ismember(s,jds);b11s(s)=b11s(s)-wp2(s);b22s(s)=b22s(s)-wp2(s);b33s(s)=b33s(s)-wp2(s);end
end

% Full M assembly
for idx=1:SNJ
 jjx=idx;jjy=idx+SNJ1;jjz=idx+2*SNJ1;
 M(jjx,jjx)=cs(idx);M(jjx,SNJ3+1)=b11(idx);M(jjx,SNJ3+2)=b12(idx);M(jjx,SNJ3+3)=b13(idx);
 M(jjy,jjy)=cs(idx);M(jjy,SNJ3+1)=b21(idx);M(jjy,SNJ3+2)=b22(idx);M(jjy,SNJ3+3)=b23(idx);
 M(jjz,jjz)=cs(idx);M(jjz,SNJ3+1)=b31(idx);M(jjz,SNJ3+2)=b32(idx);M(jjz,SNJ3+3)=b33(idx);
end
% E(J) coupling
tp=-1;
for idx=1:SNJ1;M(SNJ3+1,idx)=tp;end
for idx=1:SNJ1;M(SNJ3+2,SNJ1+idx)=tp;end
for idx=1:SNJ1;M(SNJ3+3,2*SNJ1+idx)=tp;end
% Per-species J terms
for s=1:S
 M(SNJ1-S+s,SNJ3+1)=b11s(s);M(SNJ1-S+s,SNJ3+2)=b12s(s);M(SNJ1-S+s,SNJ3+3)=b13s(s);
 M(2*SNJ1-S+s,SNJ3+1)=b21s(s);M(2*SNJ1-S+s,SNJ3+2)=b22s(s);M(2*SNJ1-S+s,SNJ3+3)=b23s(s);
 M(3*SNJ1-S+s,SNJ3+1)=b31s(s);M(3*SNJ1-S+s,SNJ3+2)=b32s(s);M(3*SNJ1-S+s,SNJ3+3)=b33s(s);
end
% E(B)/B(E)
M(SNJ3+1,SNJ3+5)=c2*kz;M(SNJ3+2,SNJ3+4)=-c2*kz;M(SNJ3+2,SNJ3+6)=c2*kx;M(SNJ3+3,SNJ3+5)=-c2*kx;
M(SNJ3+4,SNJ3+2)=-kz;M(SNJ3+5,SNJ3+1)=kz;M(SNJ3+5,SNJ3+3)=-kx;M(SNJ3+6,SNJ3+2)=kx;

omega=eig(full(M));
[~,ord]=sort(imag(omega),'descend');omega=omega(ord);

fprintf('MATLAB full M eigenvalues at k/kn=%.1f, theta=%d:\n',knorm,theta);
for i=1:min(10,length(omega))
 fprintf('  %d: wr/wn=%.6f, wi/wn=%.6e\n',i,real(omega(i))/wn,imag(omega(i))/wn);
end
gr=omega(imag(omega)>1e-4);
fprintf('\nGrowing: %d\n',length(gr));
for i=1:min(5,length(gr))
 fprintf('  wr/wn=%.6f, wi/wn=%.6e\n',real(gr(i))/wn,imag(gr(i))/wn);
end

% Also show modes near 63 for comparison with kwout
fprintf('\nModes near wr/wn=63:');
for i=1:length(omega);if abs(real(omega(i))/wn-63)<5;fprintf('\n  wr/wn=%.6f, wi/wn=%.6e',real(omega(i))/wn,imag(omega(i))/wn);end;end
fprintf('\n');

save('muschietti17_full_export.mat','omega','wn','cs','b11','b22','b33','b11s','b22s','b33s','NN','SNJ');
fprintf('Saved.\n');
