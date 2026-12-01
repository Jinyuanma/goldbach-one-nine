"""Main-term sensitivity at the 4600 endpoint (errors set to zero, labels not rechecked).

Usage: python3 -B sens.py LOWER_LOG UPPER_LOG BASE MARKED SWITCH [PATTERN_TAIL]
Prints ordinary main minus triple, quartet and the old bad-pair principal term.
Does not modify any project file.
"""
import io, json, sys, contextlib
from fractions import Fraction as Q
from functools import partial

import verify_chen_one_nine_middle_budget as mb
from verify_chen_one_nine_smoothed import FINITE_WEIGHTS, SMOOTHING
from verify_chen_one_nine_triangular import common, finite_switch_principal, st

lower, upper = int(sys.argv[1]), int(sys.argv[2])
base, marked, switch = (Q(x) for x in sys.argv[3:6])
tail = sys.argv[6] if len(sys.argv) > 6 else '0.00031'
captured = {}

def switch_main(*args):
    tri, quad, bad = finite_switch_principal(
        *args, upper_log=upper, switch_levels=(switch,) * 3,
        product_smoothing=SMOOTHING, smaller_first=True)
    captured.update(tri=tri, quad=quad, bad=bad)
    return tri, quad, bad / (1 + common.RELATIVE_ALLOWANCE)

data = json.loads(FINITE_WEIGHTS.read_text())
data.update(lower_log_n=lower, base_level=str(base), level=str(marked),
            switch_log_width=str(mb.SWITCH_WIDTH), pattern_tail=tail, residual_floor='0.00021')
out = io.StringIO()
try:
    with contextlib.redirect_stdout(out):
        st.verify(data, label_check=lambda *a, **k: None,
                  error_bound=lambda *a, **k: Q(0), switch_main=switch_main,
                  pair_main_bound=common.chord_two_primes)
except AssertionError:
    pass
margin = [l for l in out.getvalue().splitlines() if l.startswith('Lower main term margin')]
print(f'L={lower}..{upper} base={base} marked={marked} switch={switch} tail={tail}',
      'triple=%.6f quad=%.6f bad=%.6f' % tuple(float(captured[k]) for k in ('tri', 'quad', 'bad')),
      margin[0] if margin else out.getvalue()[-400:], flush=True)
