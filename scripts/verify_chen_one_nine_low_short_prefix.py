"""Complete the signed short-column bound by directed residue prefixes."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import pairwise, product
from math import isqrt, prod
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from verify_chen_one_nine_low_poly_triples import SCREEN, WINDOWS, screen_to, short_primes
from verify_chen_one_nine_low_poly_weight import switch_coefficients
from verify_chen_one_nine_low_range import density, exp_interval, upper_integer
from verify_chen_one_nine_low_signed_short import (
    CELLS_PER_UNIT, UNIT, ShortCorrelations, lorentzian_terms, signed_bounds, subsets,
)
from verify_chen_one_nine_low_stopping_switch import directed_bound, grouped_conductors, stop_support

SCALE = 1 << 48
CONFIGURATIONS = (
    (149, 1_200_000, "0.2", "0.025", "0.025"),
    (109, 600_000, "0.2", "0.025", "0.025"),
    (109, 600_000, "0.065", "0.025", "0.025"),
    (149, 800_000, "0.035", "0.075", "0.025"),
    (197, 750_000, "0.01", "0.075", "0.0125"),
)


def prime_bins(primes, left, right, ramps=None):
    """Compute log bins by enclosing their exponential endpoints on one grid."""
    grid = 10**35
    lo, hi = exp_interval(left)
    lower, upper = lo * grid // 1, upper_integer(hi, grid)
    lo, hi = exp_interval(Q(1, CELLS_PER_UNIT))
    step_lo, step_hi = lo * grid // 1, upper_integer(hi, grid)
    j = 0
    for q in primes:
        while True:
            edge_lo, edge_hi = (lower * step_lo // grid, (upper * step_hi + grid - 1) // grid)
            if edge_lo // grid != edge_hi // grid:
                lo, hi = exp_interval(left + Q(j + 1, CELLS_PER_UNIT))
                edge_lo, edge_hi = lo * grid // 1, upper_integer(hi, grid)
            assert edge_lo // grid == edge_hi // grid
            if q <= edge_lo // grid:
                break
            j += 1
            lower, upper = edge_lo, edge_hi
        assert j < upper_integer((right - left) * CELLS_PER_UNIT, 1)
        root = isqrt(SCALE**2 // q)
        weight_lo, weight_hi = root, root + 1
        if ramps is not None:
            lo, hi = ramps[j]
            weight_lo = root * lo // SCALE
            weight_hi = ((root + 1) * hi + SCALE - 1) // SCALE
        yield q, j, weight_lo, weight_hi


def mode_rows(count, r_lo, r_hi):
    step_lo = exp_interval(-r_hi / CELLS_PER_UNIT)[0] * SCALE // 1
    step_hi = upper_integer(exp_interval(-r_lo / CELLS_PER_UNIT)[1], SCALE)
    lower = upper = SCALE
    for _ in range(count):
        yield lower, upper
        lower = lower * step_lo // SCALE
        upper = (upper * step_hi + SCALE - 1) // SCALE


def compressed_coefficients():
    """Replace intermediate squared radii by their convex chord upper bounds."""
    anchors = (1, 2, 3, 5, 8, 12, 18, 28)

    def squared_radius(j):
        return (j + Q(1, 2)) * (j + Q(3, 2))

    weights = defaultdict(Q)
    for j, coefficient in switch_coefficients().items():
        if j in anchors:
            weights[j] += abs(coefficient)
            continue
        lo, hi = next((lo, hi) for lo, hi in pairwise(anchors) if lo < j < hi)
        fraction = (squared_radius(j) - squared_radius(lo)) / (squared_radius(hi) - squared_radius(lo))
        weights[lo] += (1 - fraction) * abs(coefficient)
        weights[hi] += fraction * abs(coefficient)
    assert sum(weights.values()) == sum(map(abs, switch_coefficients().values()))
    return dict(sorted(weights.items()))


class PrefixCorrelations:
    def __init__(self, executable, left, right, conductors, *, compressed=False, primes=None, ramps=None):
        if primes is None:
            primes = short_primes(left, right)
        assert primes[0] > max(max(f) for f in conductors)
        self.modes = tuple(lorentzian_terms(compressed_coefficients() if compressed else None))
        self.diagonal = sum(coefficient / (2 * lo) for coefficient, lo, _ in self.modes)
        max_difference = primes[-1] - primes[0]
        moduli = sorted({prod(d) for f in conductors for d in subsets(f) if 2 * prod(d) <= max_difference})
        bins = upper_integer((right - left) * CELLS_PER_UNIT, 1)
        rows = list(prime_bins(primes, left, right, ramps))
        if ramps is None:
            self.harmonic = Q(sum((UNIT + p - 1) // p for p in primes), UNIT)
        else:
            self.harmonic = Q(sum((hi**2 * UNIT + SCALE**2 - 1) // SCALE**2 for _, _, _, hi in rows), UNIT)
        payload = [f"{len(primes)} {bins} {len(self.modes)} {len(moduli)}"]
        payload.extend(" ".join(map(str, row)) for row in rows)
        payload.append(" ".join(map(str, moduli)))
        weights = []
        for coefficient, lo, hi in self.modes:
            rows = list(mode_rows(bins, lo, hi))
            assert len(rows) > 1
            lower_decay = Q(rows[1][0], SCALE)
            assert lower_decay > 0
            # A true log gap differs from its bin gap by at most one mesh unit.
            weights.append((coefficient * lower_decay / hi, coefficient / (lower_decay * lo)))
            payload.extend(f"{lower} {upper}" for lower, upper in rows)
        result = subprocess.run(
            [str(executable)], input="\n".join(payload) + "\n", capture_output=True, text=True, check=True,
        )
        sums = defaultdict(lambda: [0, 0])
        for row, expected in zip(result.stdout.splitlines(), product(moduli, range(len(weights))), strict=True):
            modulus, mode, lo, hi = map(int, row.split())
            assert (modulus, mode) == expected and 0 <= lo <= hi < 2**126
            lower, upper = weights[mode]
            sums[modulus][0] += lower * lo * UNIT / SCALE**2 // 1
            sums[modulus][1] += upper_integer(upper * hi / SCALE**2, UNIT)
        self.sums = dict(sums)

    def short_energy(self, factors):
        off_diagonal = 0
        for d in subsets(factors):
            lo, hi = self.sums.get(prod(d), (0, 0))
            signed = -lo if (len(factors) - len(d)) % 2 else hi
            off_diagonal += prod(p - 1 for p in d) * signed
        return self.harmonic * self.diagonal + Q(off_diagonal, UNIT * prod(p - 2 for p in factors))


def crosscheck(executable):
    left, right = Q(7), Q("7.08")
    conductors = ((3,), (5,), (11,), (23,), (3, 5), (3, 11), (3, 5, 23))
    pairwise_table = ShortCorrelations(left, right, 23)
    prefix_table = PrefixCorrelations(executable, left, right, conductors)
    moduli = {prod(d) for f in conductors for d in subsets(f)}
    for d in moduli:
        lo, hi = pairwise_table.residue_sum(d)
        prefix_lo, prefix_hi = prefix_table.sums.get(d, (0, 0))
        assert max(lo, prefix_lo) <= min(hi, prefix_hi)
        assert (hi == 0) == (prefix_hi == 0)


def compile_prefix(executable):
    source = Path(__file__).with_name("verify_chen_short_prefix.c")
    subprocess.run(["cc", "-O3", "-std=c17", "-Wall", "-Wextra", "-Werror",
                    str(source), "-o", str(executable)], check=True)


def verify(first_window=None):
    total = deletion = Q(0)
    with TemporaryDirectory() as temporary:
        executable = Path(temporary) / "short-prefix"
        compile_prefix(executable)
        crosscheck(executable)
        for index, ((left, right), (cap, level, price, selection_ramp, smoothing)) in enumerate(
            zip(pairwise(WINDOWS), CONFIGURATIONS, strict=True)
        ):
            ramp = Q(smoothing)
            tree = stop_support(left, right, cap, Q(selection_ramp), level, Q(price))
            conductors = grouped_conductors(tree)
            table = PrefixCorrelations(executable, left, right, conductors[1], compressed=True) if index >= 2 else None
            old, new = signed_bounds(left, right, ramp, conductors[1], table, exact_pointwise=index < 2)
            if index == 0 and first_window is not None:
                old = new
                new = first_window(executable, left, right, ramp, conductors[1], new)
            previous = directed_bound(left, right, cap, ramp, conductors, False, spectral_bounds=old)
            signed = directed_bound(left, right, cap, ramp, conductors, False, spectral_bounds=new)
            total += signed[0]
            deletion += signed[1]
            assert signed[0] <= previous[0]
            print(f"({float(left):g}, {float(right):g}] cap {cap}, support {len(tree)}, "
                  f"principal {float(signed[2]):.10f}, residue {float(signed[3]):.10f}, "
                  f"upper {float(signed[0]):.10f}", flush=True)
    pair_deletion = Q("0.117292") * prod(map(density, SCREEN)) / prod(map(density, screen_to(79)))
    assert deletion + pair_deletion < Q(1, 2)
    assert total < Q("0.224746")
    print(f"Full triple upper {float(total):.10f}, margin at budget 0.148012: {float(Q('0.148012') - total):.10f}, "
          f"deletion with bad pairs {float(deletion + pair_deletion):.10f}")
    return total


if __name__ == "__main__":
    verify()
