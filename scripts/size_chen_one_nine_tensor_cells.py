# Count exponent cells (width w) for squarefree moduli in one dyadic slab of
# total exponent ~0.52: largest prime exponent in (0.100,0.183], other primes
# at least a_min*w, at most 34 primes. Count multisets with exact unit sum.
from math import log
from functools import lru_cache
import sys
def count(w, a_min, total=0.52, kmax=34):
    S=round(total/w); lo1=round(0.100/w)+1; hi1=round(0.183/w)
    # f[k][s][m]: number of non-increasing sequences of k parts each in [a_min, m] summing to s
    @lru_cache(None)
    def f(k,s,m):
        if s==0: return 1 if k>=0 else 0
        if k==0 or m<a_min or s<a_min: return 0
        # choose number of parts with value m, or skip m
        tot=f(k,s,m-1)
        j=1
        while j<=k and j*m<=s:
            tot+=f(k-j,s-j*m,m-1); j+=1
        return tot
    sys.setrecursionlimit(100000)
    tot=0
    for a1 in range(lo1,hi1+1):
        tot+=f(kmax-1,S-a1,a1)
    return tot
for w,amin in [(0.001,100),(0.001,50),(0.001,20),(0.002,10),(0.001,10),(0.001,5)]:
    c=count(w,amin)
    print(f"w={w} min prime exponent={amin*w:.3f}: cells/slab={c:.3g} = e^{log(c):.1f}" if c else f"w={w} amin={amin}: 0")
