"""Check the stratified 1+1.9 certificate under Dirichlet GRH."""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from math import comb, isqrt, prod
from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile

import verify_chen_one_nine_half_level as common

ROOT = Path(__file__).resolve().parents[1]
COEFFICIENTS = ROOT / 'candidate_results' / 'chen_one_nine_stratified.json'
LABEL_CUTOFF = 2**32
LABEL_SCALE = 10**16
INITIAL_LABEL = 7_413_071_400_000_000
FINITE_LOSS = Q('0.000007')
LABEL_LOSS = Q('0.000041')
MESH = 660
SIEVE_GRID = 100_000
GRID = common.UNITS
LOG_SCALE = common.LOG_SCALE
TAIL = common.TAIL
BOX = common.BOX_LOG_WIDTH
PAD = common.BOX_ALLOWANCE
MARK_GROUPS = (('prime_penalties', 1, -1), ('pair_credits', 2, 1),
               ('triple_penalties', 3, -1), ('quartic_penalties', 4, -1),
               ('quartic_credits', 4, 1))


def log_upper(n):
    return Q(common.log_bounds(n, 1)[1], LOG_SCALE)


def verify_labels(level, lower_log, *, head_modulus=None):
    constant, twin_product = common.mertens_constant_lower()
    assert constant > Q(INITIAL_LABEL, LABEL_SCALE)
    assert twin_product > common.SINGULAR_SERIES_FLOOR
    with TemporaryDirectory(prefix='chen-rosser-') as scratch, TemporaryFile(mode='w+t') as bins:
        binary = Path(scratch) / 'verify_labels'
        subprocess.run([
            'cc', '-std=c17', '-O3', '-Wall', '-Wextra', '-Werror', '-pedantic',
            str(ROOT / 'scripts' / 'verify_chen_rosser_labels.c'), '-o', str(binary),
        ], check=True)
        subprocess.run([binary, str(INITIAL_LABEL)], stdout=bins, check=True)
        bins.seek(0)
        previous = 0
        count = 0
        for line in bins:
            right, lower = map(int, line.split())
            assert previous < right < LABEL_CUTOFF
            upper_log = common.log_bounds(right, 1)[1]
            assert (lower * LOG_SCALE * FINITE_LOSS.denominator
                    > upper_log * LABEL_SCALE * (FINITE_LOSS.denominator - FINITE_LOSS.numerator)), right
            previous = right
            count += 1
    assert count == 131_887 and previous == LABEL_CUTOFF - 1
    mertens_loss = Q('0.0000000001')
    assert (1 - FINITE_LOSS) * (1 - mertens_loss) > 1 - LABEL_LOSS
    assert (Q(3, 25) * log_upper(LABEL_CUTOFF) / isqrt(LABEL_CUTOFF)
            + Q(1, LABEL_CUTOFF - 2) + mertens_loss < LABEL_LOSS)
    if head_modulus is None:
        head_modulus = common.HEAD_MODULUS
    assert level / (1 - LABEL_LOSS) + log_upper(head_modulus) / lower_log < Q(1, 2)
    print(f'Finite Rosser label bins checked: {count:,}', flush=True)


def factor_weights(intervals, cutoffs, denominator, base, singles, pairs, quartets, *,
                   higher_marks=(), pattern_tail=TAIL):
    def weight(indices):
        return sum(
            coefficient - sum(singles.get((j, i), 0) for i in indices)
            + sum(pairs.get((j, i, k), 0) for i, k in combinations(indices, 2))
            + sum(sign * sum(entries.get((j, *marks), 0) for marks in combinations(indices, order))
                  for order, sign, entries in higher_marks)
            for j, (cutoff, coefficient) in enumerate(zip(cutoffs, base, strict=True))
            if cutoff <= intervals[indices[0]][0]
        )

    n = len(intervals)
    assert all(weight((i,)) <= denominator for i in range(n))
    for i, j in combinations_with_replacement(range(n), 2):
        if intervals[i][0] + intervals[j][0] < GRID:
            assert weight((i, j)) <= denominator, (i, j)

    patterns_checked = 0
    max_factors = GRID // intervals[0][0]
    tail_weights = {}
    for key, value in quartets.items():
        marks, cutoff = common.quartet_parts(key)
        tail_weights.setdefault(marks, []).append((cutoff, value))
    for size in range(4, max_factors + 1):
        for indices in common.feasible_patterns(intervals, size, tail=pattern_tail):
            patterns_checked += 1
            value = weight(indices)
            if value <= 0:
                continue
            charge = 0
            for positions in combinations(range(size), 4):
                marked = tuple(indices[pos] for pos in positions)
                if marked in tail_weights:
                    residual = next((i for pos, i in enumerate(indices) if pos not in positions), n)
                    charge += sum(result for cutoff, result in tail_weights[marked] if cutoff <= residual)
            assert value <= charge, (indices, value, charge)
    print(f'Exact factor patterns checked: {patterns_checked:,}', flush=True)
    return {
        indices: Q(value, denominator * common.multiplicity(indices))
        for indices in common.feasible_patterns(intervals, 3, tail=pattern_tail)
        if (value := weight(indices)) > 0
    }


def coefficient_totals(singles, pairs, denominator):
    single_mass = Counter()
    pair_mass = Counter()
    for (_, i), value in singles.items():
        single_mass[i] += value
    for (_, i, j), value in pairs.items():
        pair_mass[i, j] += value
    return Q(max(single_mass.values()), denominator), Q(max(pair_mass.values()), denominator)


def ordinary_progression_masses(intervals, denominator, marks_by_group):
    harmonic = [Q(common.log_bounds(hi, lo)[1], LOG_SCALE) for lo, hi in intervals]
    # Odd multiples of a marked product Q contribute at most (H/Q + 1)/2.
    # The additive term and each prime reciprocal mass cost a relative 10^-6.
    relative = Q('1.000001')
    return {
        key: relative**(order + 1) * sum(
            Q(value, denominator * common.multiplicity(marks)) * prod(harmonic[i] for i in marks)
            for (_, *marks), value in marks_by_group[key].items()
        )
        for key, order, _ in MARK_GROUPS
    }


def higher_mark_main(intervals, cutoffs, level, sieve, entries, denominator, *, order, upper):
    # F is decreasing and convex. For du/u on an interval, the mean
    # coordinate is its logarithmic mean, at most the arithmetic midpoint.
    # The chord at both exponent sums therefore gives a trapezoid upper bound.
    cell_rows = []
    for lo, hi in intervals:
        mesh = common.ceil_div(hi - lo, 24)
        cell_rows.append([(a, b, common.log_bounds(b, a)[int(upper)])
                          for a, b in common.cells(lo, hi, mesh)])
    main = Q(0)
    scale = LOG_SCALE**(order + 1)
    measure = common.INTEGRAL_SCALE
    for (j, *indices), value in entries.items():
        cutoff = cutoffs[j]
        if upper:
            assert level - sum(intervals[i][1] for i in indices) >= cutoff
        total = 0
        for cell in product(*(cell_rows[i] for i in indices)):
            residual_hi = level - sum(a for a, _, _ in cell)
            residual_lo = level - sum(b for _, b, _ in cell)
            log_mass = prod(r for _, _, r in cell)
            if upper:
                mass_hi = common.sieve_at(residual_hi, cutoff, True, sieve, grid=SIEVE_GRID)
                mass_lo = common.sieve_at(residual_lo, cutoff, True, sieve, grid=SIEVE_GRID)
                total += common.ceil_div(
                    2 * (mass_hi * residual_lo + mass_lo * residual_hi) * log_mass * GRID * measure,
                    scale * residual_lo * residual_hi,
                )
            elif residual_lo > 2 * cutoff:
                mass_lo = common.sieve_at(residual_lo, cutoff, False, sieve, grid=SIEVE_GRID)
                total += 4 * mass_lo * log_mass * GRID * measure // (scale * residual_hi)
        main += Q(total * value, denominator * common.multiplicity(indices) * measure)
    return main


def block_error_coefficient(first_min, second_mass, lower_log, switch_width):
    norm_square = Q('1.000001') * switch_width * second_mass / (first_min * lower_log**2)
    norm_scale = 10**13
    norm_upper = Q(isqrt(norm_square * norm_scale**2 // 1) + 1, norm_scale)
    assert norm_upper < 1
    return 51 * norm_upper + Q(1, lower_log**2)


def progression_budget(a, level, lower_log, switch_width, ordinary_weight, intervals,
                       triple_weights, quartet_weights):
    log_l = log_upper(lower_log)
    log_ten = log_upper(10)
    delta = Q(1, 2) - level / (1 - LABEL_LOSS)
    assert 7 * a > Q(1, 2)
    assert 2 * a < common.BAD_PAIR_CUTOFF * (1 - TAIL)
    assert 2 * 36**2 < 51**2
    assert GRID * switch_width < lower_log
    assert lower_log * switch_width > a
    assert (switch_width + 14 * BOX) / lower_log < PAD
    # Relative prime-cell and Mertens errors, and the subsidiary large-sieve terms.
    assert 100 * log_ten + 4 * log_l < a * lower_log / 2
    assert (1 + Q('0.0000000001'))**14 < 1 + common.RELATIVE_ALLOWANCE
    assert (1 - Q('0.0000000001'))**4 * (1 - 2 * BOX) > 1 - common.RELATIVE_ALLOWANCE
    assert 5 < (a / 8 - delta) * lower_log
    assert 6 * log_ten + 5 * log_l < (a / 8 - delta) * lower_log
    assert 2 < a * lower_log / 2
    assert 12 * log_ten + 2 * log_l < a * lower_log / 2
    assert Q(1, 10**12) * Q(2, 25) * (1 + Q(1, lower_log))**2 < Q(1, 10**6) * switch_width
    assert 1 < a * lower_log / 50
    assert 6 * log_ten + log_l < a * lower_log / 50
    assert Q(1, 1) / (a * lower_log) + 3 / (a * lower_log)**2 < Q('0.0005')
    assert Q('1.001') * Q('1.000001') < Q('1.002')
    assert (Q(100, 49) + Q('0.000001')) * Q('1.000001')**3 < Q('2.042')

    # Sum the per-block charges with the angular supports of the marked primes.
    bad_min = common.BAD_PAIR_CUTOFF * (1 - TAIL)
    bad_width = Q('0.054')
    assert 1 - 2 * bad_min < bad_width
    bound = block_error_coefficient(bad_min, Q('1.001') / bad_min, lower_log, switch_width)
    switch_error = bound * (bad_width / switch_width + Q(2, lower_log))
    harmonic = [Q(common.log_bounds(hi, lo)[1], LOG_SCALE) for lo, hi in intervals]
    for family, is_quartet in ((triple_weights, False), (quartet_weights, True)):
        for indices, weight in family.items():
            lo, hi = intervals[indices[0]]
            if is_quartet:
                choices = common.quartet_multiplicity_bound(indices, intervals)
                second = Q('2.042') * prod(harmonic[i] for i in indices[1:]) / Q(intervals[indices[1]][0], GRID)
            else:
                choices = 1 + (indices[1] == indices[2])
                second = Q('1.002') * harmonic[indices[1]] / Q(intervals[indices[2]][0], GRID)
            bound = block_error_coefficient(Q(lo, GRID), second / choices, lower_log, switch_width)
            switch_error += 4 * choices * weight * bound * (Q(hi - lo, GRID) / switch_width + Q(2, lower_log))
    coefficient = (switch_error + ordinary_weight) / common.SINGULAR_SERIES_FLOOR
    print(f'Progression coefficient: {float(coefficient):.6f}', flush=True)
    assert delta * lower_log > 3
    pieces = 1
    while delta * lower_log > 20 * pieces:
        pieces *= 2
    exp_upper = Q(common.exp_bounds(-delta * lower_log / pieces)[1], LOG_SCALE)**pieces
    progress = coefficient * common.HEAD_MODULUS * lower_log**3 * exp_upper
    for power_ten, power_l, exponent in ((3, 2, TAIL), (3, 2, a), (3, 2, Q(1)),
                                          (8, 2, 1 - level / 2), (6, 1, a)):
        assert power_l < exponent * lower_log
        assert (power_ten + 7) * log_ten + power_l * log_l < exponent * lower_log
    return progress + Q(5, 10**7)

def switched_principal(intervals, triple_weights, quartets, denominator, level, lower_log, switch_width):
    omega = switch_width + 13 * BOX
    bands = []
    for upper in (2, 5, 10, None):
        radial_upper = TAIL if upper is None else Q(upper, lower_log)
        allowance = radial_upper + (omega + BOX) / lower_log
        bands.append((upper, Q(allowance * GRID // 1 + 1, GRID)))
    padding = common.scaled(PAD)
    expanded = [common.extend_interval(bounds, padding) for bounds in intervals]
    triple = quartet = Q(0)
    for mass, allowance in common.radial_weights(bands, lower_log, switch_width=switch_width):
        units = common.scaled(allowance)
        triple += 4 / level * mass * sum(
            weight * Q(intervals[k][0], intervals[k][0] - units)
            * common.triple_volume(expanded[i], expanded[j],
                                   (intervals[k][0] - padding, intervals[k][1] + units), mesh=MESH)
            for (i, j, k), weight in triple_weights.items()
        )
        quartet += 4 / level * mass * sum(
            Q(value, denominator) * common.rough_volume(indices, intervals, units)
            for indices, value in quartets.items()
        )
    min_product = (1 - TAIL) * lower_log - omega
    angular = Q(1, 19) + (20 * switch_width + 40 * BOX) / (19 * min_product)
    ratio = (1 + angular) / (1 - angular)
    angular_integral = Q(common.log_bounds(ratio.numerator, ratio.denominator)[1], LOG_SCALE)
    radial = Q(common.exp_bounds(omega)[1], LOG_SCALE) + 1 / min_product
    bad = 4 / level * radial * angular_integral
    return triple, quartet, bad


def verify(data=None, *, label_check=None, error_bound=None, switch_main=None, mass_correction=Q(0),
           pair_main_bound=common.two_primes):
    if data is None:
        data = json.loads(COEFFICIENTS.read_text())
    label_check = label_check or verify_labels
    error_bound = error_bound or progression_budget
    switch_main = switch_main or switched_principal
    denominator = data['denominator']
    level, lower_log = Q(data['level']), data['lower_log_n']
    base_level = Q(data.get('base_level', level))
    switch_width = Q(data['switch_log_width'])
    points = [common.scaled(Q(x)) for x in data['points']]
    cutoffs = [common.scaled(Q(x)) for x in data['cutoffs']]
    intervals = list(zip(points, points[1:]))
    base = data['base_weights']
    marks_by_group = {}
    for key, _, _ in MARK_GROUPS:
        rows = data[key] if key in ('prime_penalties', 'pair_credits') else data.get(key, [])
        marks_by_group[key] = {tuple(row[:-1]): row[-1] for row in rows}
        assert len(marks_by_group[key]) == len(rows)
    singles, pairs = (marks_by_group[key] for key, _, _ in MARK_GROUPS[:2])
    higher_marks = [(order, sign, marks_by_group[key]) for key, order, sign in MARK_GROUPS[2:]
                    if marks_by_group[key]]
    level_overrides = data.get('ordinary_mark_levels', {})
    assert level_overrides.keys() <= marks_by_group.keys()
    mark_levels = {key: Q(level_overrides.get(key, level)) for key in marks_by_group}
    assert all(0 < t < Q(1, 2) for t in mark_levels.values())
    pattern_tail = Q(data.get('pattern_tail', TAIL))
    quartets = {tuple(row[:-1]): row[-1] for row in data['quartet_penalties']}
    assert 0 < switch_width < Q(1, 100) and lower_log >= 4_600 and 0 < base_level <= level < Q(1, 2)
    assert denominator > 0 and 0 < points[0] == cutoffs[0] and points[-1] == GRID - points[0]
    assert cutoffs == sorted(set(cutoffs)) and all(z in points[:-1] for z in cutoffs)
    assert all(0 < lo < hi for lo, hi in intervals)
    assert len(cutoffs) == len(base) and all(v >= 0 for v in base) and sum(base) == denominator
    assert len(quartets) == len(data['quartet_penalties'])
    assert 0 < pattern_tail <= TAIL
    assert all(0 < v <= denominator for v in (*singles.values(), *pairs.values(), *quartets.values()))
    n, c = len(intervals), len(cutoffs)
    assert all(0 <= j < c and 0 <= i < n and intervals[i][0] >= cutoffs[j] for j, i in singles)
    assert all(0 <= j < c and 0 <= i <= k < n and intervals[i][0] >= cutoffs[j] for j, i, k in pairs)
    for order, _, entries in higher_marks:
        assert all(0 < v <= denominator for v in entries.values())
        assert all(len(marks) == order and marks == sorted(marks) and 0 <= j < c
                   and 0 <= marks[0] <= marks[-1] < n and intervals[marks[0]][0] >= cutoffs[j]
                   for j, *marks in entries)
    for key in quartets:
        assert len(key) in (4, 5)
        (i, j, k, ell), cutoff = common.quartet_parts(key)
        assert 0 <= i <= j <= k <= ell < n and j <= cutoff <= ell

    label_check(max(level, *mark_levels.values()), lower_log)
    triple_weights = factor_weights(intervals, cutoffs, denominator, base, singles, pairs, quartets,
                                    higher_marks=higher_marks, pattern_tail=pattern_tail)
    quartet_weights = {indices: Q(v, denominator * common.multiplicity(indices[:4]))
                       for indices, v in quartets.items()}
    single_max, pair_max = coefficient_totals(singles, pairs, denominator)
    a = Q(points[0], GRID)
    max_factors = 1 // a
    assert 1 + max_factors * single_max + max_factors * (max_factors - 1) * pair_max / 2 < 100
    assert 2 * (1 + 6 * single_max + 15 * pair_max) < 100
    weight_bound = Q(100)
    for order, _, entries in higher_marks:
        marked_mass = Counter()
        for (_, *marks), value in entries.items():
            marked_mass[tuple(marks)] += value
        weight_bound += comb(max_factors, order) * Q(max(marked_mass.values()), denominator)
    assert weight_bound < (2000 if any(order == 4 for order, _, _ in higher_marks) else 1000)
    assert sum(len(entries) for _, sign, entries in higher_marks if sign > 0) < 10_000
    masses = ordinary_progression_masses(intervals, denominator, marks_by_group)
    ordinary_weight = Q('0.195') / 2 * (1 + sum(masses.values()))
    grouped = {}
    if level_overrides:
        grouped['marked_layers'] = tuple((mark_levels[key], mass) for key, mass in masses.items())
    error = error_bound(a, level, lower_log, switch_width, ordinary_weight, intervals,
                        triple_weights, quartet_weights, **grouped)
    lower, upper = common.sieve_tables(SIEVE_GRID)
    scaled_levels = {key: common.scaled(t) for key, t in mark_levels.items()}
    base_lev = common.scaled(base_level)
    cutoff_weight = sum(Q(v, denominator) * common.sieve_at(base_lev, z, False, lower, grid=SIEVE_GRID)
                        for z, v in zip(cutoffs, base, strict=True) if v)
    base_main = 4 / base_level * cutoff_weight / LOG_SCALE
    single_main = sum(
        Q(v, denominator) * common.one_prime(intervals[i], cutoffs[j], scaled_levels['prime_penalties'], upper,
                                              mesh=MESH, sieve_grid=SIEVE_GRID)
        for (j, i), v in singles.items()
    )
    higher_main = Counter()
    for key, order, sign in MARK_GROUPS[2:]:
        if marks_by_group[key]:
            higher_main[sign] += higher_mark_main(
                intervals, cutoffs, scaled_levels[key], upper if sign < 0 else lower,
                marks_by_group[key], denominator, order=order, upper=sign < 0,
            )
    padding = common.scaled(PAD)
    pair_main = sum(
        Q(v, denominator) * pair_main_bound(
            common.extend_interval(intervals[i], -padding), common.extend_interval(intervals[k], -padding),
            i == k, cutoffs[j], scaled_levels['pair_credits'] - padding, lower,
            mesh=MESH, sieve_grid=SIEVE_GRID,
        ) for (j, i, k), v in pairs.items()
    )
    triple, quartet, bad = switch_main(intervals, triple_weights, quartets, denominator,
                                      level, lower_log, switch_width)
    ordinary_main = ((1 - common.RELATIVE_ALLOWANCE) * (base_main + pair_main + higher_main[1])
                     - (1 + common.RELATIVE_ALLOWANCE) * (single_main + higher_main[-1]))
    switched_main = (1 + common.RELATIVE_ALLOWANCE) * (triple + quartet + bad)
    uncorrected_margin = ordinary_main - switched_main
    margin = (1 + mass_correction / lower_log) * ordinary_main - switched_main
    # If the arithmetic error times L decreases, the extra mass correction
    # and error can be combined as a coefficient of L0/L in the uniform bound.
    result = min(uncorrected_margin, margin - error)
    print(f'Lower main term margin: {float(margin):.10f}')
    print(f'Upper total error: {float(error):.10f}')
    print(f'Residual margin at log N = {lower_log:,}: {float(result):.10f}')
    assert result > Q(data['residual_floor']) > 0


if __name__ == '__main__':
    verify()
