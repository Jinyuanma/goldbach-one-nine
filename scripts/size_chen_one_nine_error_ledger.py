"""Factor-by-factor ledger of the L=4600 progression errors (read-only, no project edits)."""
import json, sys
from collections import Counter
from fractions import Fraction as Q
from math import log

import verify_chen_one_nine_middle_budget as mb
from verify_chen_one_nine_smoothed import FINITE_WEIGHTS, SMOOTHING
from verify_chen_one_nine_triangular import common, st, truncated


class Done(Exception):
    pass


def ledger(a, level, lower_log, width, ordinary_weight, intervals, triple_weights, quartet_weights, **_):
    c = truncated.PRIME_FRACTION
    k = 1 - st.LABEL_LOSS
    L = lower_log
    norm_unit = c * common.SINGULAR_SERIES_FLOOR / 2
    ex = truncated.exp_neg_upper
    rows = []
    def row(name, value):
        rows.append((name, float(value), log(float(value))))
    row('normalization 1/(c*C_floor/2)', 1 / norm_unit)
    row('L^2', Q(L) ** 2)
    # ordinary
    character_constant = truncated.triangular_character_constant(L)
    base_charge = (character_constant * truncated.FOLDED_MODULUS_MASS
                   + Q('0.000001') * truncated.ORDINARY_MODULUS_MASS) * truncated.upper_sqrt(c)
    row('ord: per-character constant', character_constant)
    row('ord: folded modulus mass', truncated.FOLDED_MODULUS_MASS)
    row('ord: sqrt(c)', truncated.upper_sqrt(c))
    marks = ordinary_weight * 2 / Q('0.195') - 1
    row('ord: marked multiplicity (sum of mark masses)', marks)
    db = Q(1, 2) - mb.BASE_LEVEL / k
    dm = Q(1, 2) - level / k
    row('ord: exp(-(1/2-t_b/k)L) base', ex(db * L))
    row('ord: exp(-(1/2-t_o/k)L) marked', ex(dm * L))
    ordinary = base_charge * (Q(L)**2 * ex(db * L) + marks * Q(L)**2 * ex(dm * L)) / norm_unit
    row('ORDINARY total', ordinary)
    # switched
    fourier = truncated.verify_product_fourier(SMOOTHING)
    long_charge, mod_mass = truncated.verify_folded_switch_mass(a, L, width, mb.SWITCH_LEVEL / k)
    main_charge = truncated.short_column_leading(a, L, mb.SWITCH_LEVEL / k, long_charge)
    rho = truncated.log_upper(1 / (1 - c))
    relative = truncated.RELATIVE
    slice_cap = truncated.PRODUCT_SLICE
    minima = [Q(lo, st.GRID) for lo, _ in intervals]
    harmonic = [truncated.log_upper(Q(hi, lo)) for lo, hi in intervals]
    slices = []
    for lo, hi in intervals:
        span = Q(hi - lo, st.GRID)
        count = -(-span // slice_cap)
        slices.append((count, span / count))
    tm = Counter()
    for (i, j, kb), wgt in triple_weights.items():
        ways = 1 + (j == kb)
        tm[i] += ways * wgt**2 * Q('1.002') * harmonic[j] / minima[kb]
    qm = {i: mass for i, mass, _ in
          truncated.smooth_quartet_masses(intervals, quartet_weights, harmonic, Q('2.09'))}

    def norm(i, w):
        window = w + (rho + 3 * SMOOTHING) / L
        mass = window * tm[i] + (window + Q(1, L)) * qm.get(i, 0)
        return truncated.upper_sqrt(relative * w * mass / minima[i])

    groups = tm.keys() | qm.keys()
    assert all(Q(intervals[i][1], st.GRID) <= truncated.SHORT_COLUMN_CUT for i in groups)
    norms = sum(slices[i][0] * norm(i, slices[i][1]) for i in groups)
    unsliced = sum(norm(i, slices[i][0] * slices[i][1]) for i in groups)
    row('sw: column norms (with slicing)', norms)
    row('sw: same norms without slicing (comparison only)', unsliced)
    row('sw: long-column leading coefficient', long_charge)
    row('sw: long-column modulus mass', mod_mass)
    row('sw: short and long columns combined', main_charge)
    row('sw: product Fourier mass', fourier)
    ds = Q(1, 2) - mb.SWITCH_LEVEL / k
    row('sw: exp(-(1/2-t_s/k)L)', ex(ds * L))
    switched = norms * main_charge * fourier * Q(L)**2 * ex(ds * L) / norm_unit
    row('SWITCHED total', switched)
    for name, v, lv in rows:
        print(f'{name:52s} {v:14.6g}   log={lv:8.3f}')
    raise Done


data = json.loads(FINITE_WEIGHTS.read_text())
data.update(lower_log_n=mb.LOWER_LOG, base_level=str(mb.BASE_LEVEL), level=str(mb.MARKED_LEVEL),
            switch_log_width=str(mb.SWITCH_WIDTH), pattern_tail='0.00031', residual_floor='0.00021')
try:
    st.verify(data, label_check=lambda *a, **k: None, error_bound=ledger,
              switch_main=None, pair_main_bound=common.chord_two_primes)
except Done:
    pass
