"""Placement of the largest sieve prime among the three modulus factors of Chan Prop 3.2 (sizes only, |a|~x, U<=x^0.34). No project edits."""
# Chan Prop 3.2 conditions (15), |a|~x, U<=0.34: best sigma when the largest sieve prime (exponent up)
# must lie in factor Q1 (outer, not squared), Q2 (Chan's S slot) or Q3 (Chan's R slot).
import numpy as np
th = 7/32
g = np.arange(0, 0.6001, 0.0025)
U, Q2, Q3 = np.meshgrid(g, g, g, indexing='ij')
def best(theta, slot=None, up=0.0):
    Q1 = theta - Q2 - Q3
    ok = (Q1 >= 0) & (U <= 0.34)
    if slot == 1: ok &= Q1 >= up
    if slot == 2: ok &= Q2 >= up
    if slot == 3: ok &= Q3 >= up
    if slot == 0: ok &= Q2 == 0
    s = np.minimum.reduce([U - Q1, (1 - 2*U - Q2 - 2*Q3)/8, (2 - th - U - Q1 - 5*Q2 - 2*Q3)/15,
                           (2 - (1+2*th)*U - Q1 - (5-2*th)*Q2 - (2+2*th)*Q3)/15])
    s = np.where(ok, s, -1)
    return s.max()
for theta in (0.5298, 0.538):
    print(f'theta={theta}: free {best(theta):.5f}; no S slot (Q2=0) {best(theta,0):.5f}')
    for up in (0.10, 0.125, 0.15, 0.183):
        print(f'   p=N^{up}: in Q1 {best(theta,1,up):.5f}  in Q2(S) {best(theta,2,up):.5f}  in Q3(R) {best(theta,3,up):.5f}')
print('max level with Q2=0 and sigma>0:', max(t for t in np.arange(0.48,0.56,0.0025) if best(t,0) > 0))
