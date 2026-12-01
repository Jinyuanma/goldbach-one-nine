"""Max power saving sigma in Chan Prop 3.2 conditions (15) per modulus level theta (|a|~x, U<=x^0.34). Sizing only; grid search, no project edits."""
import numpy as np
th = 7/32
g = np.arange(0, 0.6001, 0.0025)
U, Q2, Q3 = np.meshgrid(g, g, g, indexing='ij')
def best(theta, umax=1.0):
    Q1 = theta - Q2 - Q3
    ok = (Q1 >= 0) & (U <= umax)
    s = np.minimum.reduce([U - Q1,
                           (1 - 2*U - Q2 - 2*Q3)/8,
                           (2 - th - U - Q1 - 5*Q2 - 2*Q3)/15,
                           (2 - (1+2*th)*U - Q1 - (5-2*th)*Q2 - (2+2*th)*Q3)/15,
                           np.full(U.shape, 1.0)])
    s = np.where(ok, s, -1)
    i = np.unravel_index(np.argmax(s), s.shape)
    return s[i], U[i], theta - Q2[i] - Q3[i], Q2[i], Q3[i]
for theta in (0.5, 0.5298, 0.533, 0.538, 0.55, 0.5625):
    for umax in (1.0, 0.34):
        s, u, q1, q2, q3 = best(theta, umax)
        print(f'theta={theta:.4f} Umax={umax:.2f}  sigma={s:.5f}  sigma*4600={s*4600:6.1f}  orig-sum saving sigma/4*4600={s*1150:5.1f}   u={u:.4f} q=({q1:.4f},{q2:.4f},{q3:.4f})')
