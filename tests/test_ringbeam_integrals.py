"""Debug ring beam integrals funAn, funBn, funCn."""
import numpy as np
from bo.utils.integrals import funAn, funBn, funCn
from scipy.special import jv

# Test at representative parameters for ring beam
# Species 0 from ringbeam_Umeda12: n=1e5, T=51eV, vdr=0.05*c
n = 0  # lowest harmonic
a = 0.05 * np.sqrt(2.0)  # kx*rhocs*sqrt(2), small k
b = 35.5  # vdr/vtp
c = b    # for Anabb

print("Testing funAn, funBn, funCn for ring beam parameters:")
print(f"  n={n}, a={a:.6e}, b={b:.2f}")

An = funAn(n, a, b, b)
An0 = funAn(n, a, b, 0.0)
Bn = funBn(n, a, b, b)
Cn = funCn(n, a, b, b)

print(f"  An(a,b) = {An}")
print(f"  An(a,0) = {An0}")
print(f"  Bn = {Bn}")
print(f"  Cn = {Cn}")

# For comparison: the Bessel expansion would give (for vdr=0):
from scipy.special import iv as besseli
as2 = 0.5 * a**2
gamn = besseli(n, as2) * np.exp(-abs(as2))
An_bessel = 4.0 / (np.exp(-b**2) + np.sqrt(np.pi)*b*... )  # this requires Asab
# Actually As = exp(-b²) + sqrt(pi)*b*erfc(-b)
from scipy.special import erfc
As_val = np.exp(-b**2) + np.sqrt(np.pi) * b * erfc(-b)
print(f"  As(b={b:.2f}) = {As_val:.6e}")
