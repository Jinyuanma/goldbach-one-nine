"""Exact checks for the weighted Chen switching note."""

from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from math import gcd, lcm, prod


def log_bounds(value: Fraction) -> tuple[Fraction, Fraction]:
    ratio = (value - 1) / (value + 1)
    assert 0 <= ratio < 1
    terms = 18
    lower = 2 * sum(ratio ** (2 * k + 1) / (2 * k + 1) for k in range(terms))
    remainder = 2 * ratio ** (2 * terms + 1) / ((2 * terms + 1) * (1 - ratio**2))
    return lower, lower + remainder


def verify_coefficient() -> None:
    alpha = Fraction(11, 100)
    panels = 4096
    step = (Fraction(1, 3) - alpha) / panels
    rounding = 10**10
    upper_t = upper_c = 0
    for panel in range(panels):
        left = alpha + panel * step
        right = left + step
        r = (Fraction(1, 2) - right) / 2
        g_lower = r
        if r > alpha:
            _, log_upper = log_bounds(r / alpha)
            g_lower = 2 * r - alpha - r * log_upper
        _, log_upper = log_bounds(2 - 3 * left)
        # t increases, g((1/2-t)/2) decreases, and c's integrand decreases.
        t_panel = step / (2 * left * g_lower)
        c_panel = step * log_upper / (left * (1 - left))
        upper_t += -(-(t_panel * rounding).numerator // (t_panel * rounding).denominator)
        upper_c += -(-(c_panel * rounding).numerator // (c_panel * rounding).denominator)
    lower_s = 4 * log_bounds(1 / (2 * alpha) - 1)[0]
    lower_net = lower_s - Fraction(upper_t + 2 * upper_c, rounding)
    assert lower_net > Fraction(76, 1000)
    print(f"Certified positive coefficient: greater than {float(lower_net):.9f}")


def verify_selberg_weights() -> None:
    cases = 0
    for pool in ((3, 5, 7, 11), (5, 7, 11, 13), (3, 11, 13, 17)):
        factors = {
            prod(subset): subset
            for size in range(len(pool) + 1)
            for subset in combinations(pool, size)
        }
        h = {d: Fraction(1, prod(p - 2 for p in ps)) for d, ps in factors.items()}
        g = {d: Fraction(1, prod(p - 1 for p in ps)) for d, ps in factors.items()}
        for radius in (1, 3, 7, 16, 40, 100, 900):
            support = [d for d in factors if d <= radius]
            total = sum(h[d] for d in support)
            weights = {
                d: (-1) ** len(factors[d]) * h[d] / (g[d] * total)
                * sum(h[k] for k in support if d * k <= radius and gcd(d, k) == 1)
                for d in support
            }
            assert weights[1] == 1 and max(map(abs, weights.values())) <= 1
            assert sum(map(abs, weights.values())) == sum(d * h[d] for d in support) / total
            quadratic_terms = [
                (lcm(d, e), weights[d] * weights[e] * g[lcm(d, e)])
                for d, e in product(support, repeat=2)
            ]
            assert sum(term for _, term in quadratic_terms) == 1 / total
            for p in pool:
                truncated = sum(h[d] for d in support if p * d <= radius and d % p)
                conditional = (1 + h[p] * (1 + h[p]) * truncated / total) / total
                assert conditional == sum(term for m, term in quadratic_terms if m % p)
                cases += 1
    print(f"Exact Selberg conditional main term checked in {cases} cases")


def verify_switching_partition() -> None:
    primes = [
        n for n in range(3, 200)
        if all(n % d for d in range(2, n) if d * d <= n)
    ]
    cases = diagonal_count = 0
    for even in range(200, 1200, 2):
        for z in (3, 4, 5):
            eligible = [p for p in primes if even % p]
            low = [p for p in eligible if z <= p and p**3 < even]
            high = [p for p in eligible if p**3 >= even]
            mid = [p for p in high if z * p * p <= even]
            far = [p for p in high if z * p * p > even]
            direct = {
                (a, b, c) for a in low for b, c in combinations_with_replacement(high, 2)
                if a * b * c < even
            }
            half_counts = {}
            for first, second, third, weight in ((low, mid, far, 2), (low, mid, mid, 1)):
                for a, b, c in product(first, second, third):
                    if a * b * c >= even:
                        continue
                    key = (a, min(b, c), max(b, c))
                    half_counts[key] = half_counts.get(key, 0) + weight
                    if b == c:
                        half_counts[key] += 1
                        diagonal_count += 1
            assert half_counts == dict.fromkeys(direct, 2)
            cases += 1
    assert diagonal_count > 0
    print(f"Exact switching partition checked in {cases} cases, including {diagonal_count} diagonal terms")


if __name__ == "__main__":
    verify_coefficient()
    verify_selberg_weights()
    verify_switching_partition()
