"""Use signed short-prime correlations in the first triple switching window."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, pairwise
from math import comb, isqrt, prod

from verify_chen_one_nine_low_poly_triples import (
    LOG_Y, SPLITS, UPPER, WINDOWS, round_up, short_norm, short_primes,
)
from verify_chen_one_nine_low_poly_weight import switch_coefficients, switch_mellin_moments
from verify_chen_one_nine_low_range import exp_interval, log_interval, long_column_bounds, sqrt_upper
from verify_chen_one_nine_low_stopping_switch import (
    directed_bound, grouped_conductors, middle_mass, pointwise_row, spectral_components,
    stop_support, t_factor,
)

UNIT = 10**18
CELLS_PER_UNIT = 1024


def ceil_units(value):
    return -((-value * UNIT) // 1)


def subsets(factors):
    return (part for size in range(len(factors) + 1) for part in combinations(factors, size))


def lorentzian_terms(coefficients=None):
    scale = 10**12
    if coefficients is None:
        coefficients = switch_coefficients()
    for j, coefficient in coefficients.items():
        radius_squared = (j + Q(1, 2)) * (j + Q(3, 2))
        root = isqrt(radius_squared * scale**2 // 1)
        yield abs(coefficient), Q(root, scale), Q(root + 1, scale)


@cache
def kernel_values(length):
    """Directed cosine-transform values of the Lorentzian Mellin envelope."""
    values = [[0, 0] for _ in range(length + 1)]
    for coefficient, r_lo, r_hi in lorentzian_terms():
        step_lo = exp_interval(-r_hi / CELLS_PER_UNIT)[0] * UNIT // 1
        step_hi = ceil_units(exp_interval(-r_lo / CELLS_PER_UNIT)[1])
        lo = coefficient * UNIT / (2 * r_hi) // 1
        hi = ceil_units(coefficient / (2 * r_lo))
        for pair in values:
            pair[0] += lo
            pair[1] += hi
            lo = lo * step_lo // UNIT
            hi = (hi * step_hi + UNIT - 1) // UNIT
    return tuple(tuple(pair) for pair in values)


def sum_bounds(entries):
    lo = hi = 0
    for lower, upper in entries:
        lo += lower
        hi += upper
    return lo, hi


class ShortCorrelations:
    """Cosine-kernel pair sums indexed by the difference of the short primes."""

    def __init__(self, left, right, cap):
        self.primes = short_primes(left, right)
        self.prime_set = {p for p in self.primes if p <= cap}
        self.maximum_difference = self.primes[-1] - self.primes[0]
        values = kernel_values(-((left - right) * CELLS_PER_UNIT // 1) + 2)
        self.diagonal = values[0][1]
        log_bounds = {
            p: (log_interval(p)[0] * UNIT // 1, ceil_units(log_interval(p)[1]))
            for p in self.primes
        }
        self.overall = defaultdict(lambda: [0, 0])
        self.by_prime = {p: defaultdict(lambda: [0, 0]) for p in self.prime_set}
        self.by_pair = {}
        for p, q in combinations(self.primes, 2):
            lo = (log_bounds[q][0] - log_bounds[p][1]) * CELLS_PER_UNIT // UNIT
            hi = -((log_bounds[p][0] - log_bounds[q][1]) * CELLS_PER_UNIT // UNIT)
            assert 0 <= lo <= hi < len(values)
            root = isqrt(UNIT**2 // (p * q))
            lower = 2 * values[hi][0] * root // UNIT
            upper = (2 * values[lo][1] * (root + 1) + UNIT - 1) // UNIT
            pair = lower, upper
            difference = q - p
            targets = [self.overall[difference]]
            targets.extend(self.by_prime[k][difference] for k in (p, q) if k in self.by_prime)
            for target in targets:
                target[0] += lower
                target[1] += upper
            if p in self.prime_set and q in self.prime_set:
                self.by_pair[p, q] = pair

    @cache
    def residue_sum(self, modulus, prime=None):
        table = self.overall if prime is None else self.by_prime[prime]
        step = 2 * modulus
        if len(table) < self.maximum_difference // step:
            return sum_bounds(pair for difference, pair in table.items() if difference % modulus == 0)
        return sum_bounds(table.get(difference, (0, 0))
                          for difference in range(step, self.maximum_difference + 1, step))

    def short_energy(self, factors):
        excluded = tuple(p for p in factors if p in self.prime_set)
        diagonal = sum(Q(1, q) for q in self.primes if q not in excluded)
        off_diagonal = 0
        for d in subsets(factors):
            modulus = prod(d)
            lo, hi = self.residue_sum(modulus)
            negative_lo, negative_hi = sum_bounds(self.residue_sum(modulus, q) for q in excluded)
            positive_lo, positive_hi = sum_bounds(
                self.by_pair[p, q] for p, q in combinations(excluded, 2) if (q - p) % modulus == 0
            )
            lo, hi = max(0, lo + positive_lo - negative_hi), hi + positive_hi - negative_lo
            assert 0 <= lo <= hi
            sign = (-1)**(len(factors) - len(d))
            off_diagonal += prod(p - 1 for p in d) * (hi if sign > 0 else -lo)
        answer = (diagonal * self.diagonal + Q(off_diagonal, prod(p - 2 for p in factors))) / UNIT
        assert answer > 0
        return answer


def signed_bounds(left, right, ramp, masses, table=None, *, exact_pointwise=True):
    if table is None:
        table = ShortCorrelations(left, right, max(max(factors) for factors in masses))
    moments = switch_mellin_moments(4)
    end = UPPER - left - LOG_Y + Q("0.1")
    split = (UPPER - left) / 2
    width = Q("0.3")
    long_rows = tuple(
        tuple(round_up(x, 10**8) for x in long_column_bounds(LOG_Y, end, ramp, part))
        for part in SPLITS
    )
    h, b = middle_mass(left, ramp)
    middle_column = tuple(c + d for c, d in zip(
        pointwise_row(LOG_Y, end, ramp), pointwise_row(split + width, end, width), strict=True
    ))

    def moment(row, log_f, degree):
        c, d = row
        constant = c + d * log_f
        return sum(comb(degree, j) * constant**(degree - j) * d**j * moments[j]
                   for j in range(degree + 1))

    bounds = {}
    baseline = {}
    for factors in sorted(masses, key=len):
        log_f = round_up(log_interval(prod(factors))[1])
        middle = h + b * prod(t_factor(p) for p in factors)
        integrated = min(
            min(moment(row, log_f, 4) for row in long_rows),
            middle * moment(middle_column, log_f, 2),
        )
        pointwise, correction = spectral_components(left, right, ramp, factors)
        old = short_norm(left, right, factors, exact_pointwise) * pointwise
        signed = sqrt_upper(table.short_energy(factors) * integrated)
        # Enforce the deletion comparison after the signed orthogonality step.
        below = max((bounds[tuple(q for q in factors if q != p)] / (p - 2)
                     for p in factors if len(factors) > 1), default=Q(0))
        # The recurrence needs only the base cost. The short-prime collision
        # correction satisfies the same comparison independently.
        baseline[factors] = round_up(old + correction)
        base = max(below, min(old, signed))
        bounds[factors] = base
    return baseline, {
        f: round_up(value + spectral_components(left, right, ramp, f)[1]) for f, value in bounds.items()
    }


def verify():
    ramp = Q("0.025")
    # Outward-rounded bounds from the earlier verifier on the last three windows.
    total = Q("0.032422885") + Q("0.013331137") + Q("0.004945359")
    for (left, right), (cap, level) in zip(pairwise(WINDOWS), ((149, 1_200_000), (109, 600_000))):
        support = stop_support(left, right, cap, ramp, level, Q("0.2"))
        conductors = grouped_conductors(support)
        previous, signed = signed_bounds(left, right, ramp, conductors[1])
        upper_old = directed_bound(left, right, cap, ramp, conductors, True, spectral_bounds=previous)
        upper_signed = directed_bound(left, right, cap, ramp, conductors, True, spectral_bounds=signed)
        if left == WINDOWS[0]:
            assert upper_signed[0] < upper_old[0] - Q("0.0005")
        total += min(upper_old[0], upper_signed[0])
        print(f"({float(left):g}, {float(right):g}] principal {float(upper_signed[2]):.10f}, "
              f"former residue {float(upper_old[3]):.10f}, signed residue {float(upper_signed[3]):.10f}, "
              f"upper {float(upper_signed[0]):.10f}", flush=True)
    assert total < Q("0.231686")
    print(f"Full triple upper {float(total):.10f}, margin at budget 0.148012: {float(Q('0.148012')-total):.10f}")


if __name__ == "__main__":
    verify()
