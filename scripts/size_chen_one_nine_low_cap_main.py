"""Bad-pair main term for modulus caps below 0.533 (max-prime scheme and uniform rectangle). Main terms only; no high-conductor or label checks; no project edits."""
import sys, io, contextlib
from fractions import Fraction as Q
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import verify_chen_one_nine_bad_pair_density as bp
from verify_chen_one_nine_triangular import st
print('PAIR_BUDGET', float(bp.PAIR_BUDGET))
for lim in ('0.538', '0.533', '0.5294', '0.5275', '0.525', '0.52', '0.515'):
    L = Q(lim)
    with contextlib.redirect_stdout(io.StringIO()):
        dens = bp.verify_density(lambda t: min(bp.restricted_cap(t), L), Q(100), L / 3)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bp.verify_density(lambda t: min(bp.restricted_cap(t), L), Q(100), L / 3)
    total = float(buf.getvalue().split()[-1])
    with contextlib.redirect_stdout(io.StringIO()):
        main = bp.bad_pair_main_bound(Q(str(round(total, 6))))
    lvl = (1 - st.LABEL_LOSS) * L
    with contextlib.redirect_stdout(io.StringIO()):
        plain = bp.bad_pair_main_bound(4 / lvl, sieving_exponent=lvl / 2)
    print(f'cap {lim}: max-prime density {total:.4f} main {float(main):.6f} | uniform rectangle main {float(plain):.6f}')
