"""Compare a Selberg square with the first-window stopping-tree bound."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations
from math import prod

from verify_chen_one_nine_low_poly_triples import WINDOWS, screen_to
from verify_chen_one_nine_low_range import density
from verify_chen_one_nine_low_stopping_switch import directed_bound, grouped_weighted_conductors


def selberg_conductors(primes, head_size, radius):
    head = primes[:head_size]
    tail = primes[head_size:]
    supports = {}

    def visit(factors, size, start):
        supports[factors] = Q(1, size)
        for j in range(start, len(tail)):
            new_size = size * (tail[j] - 2)
            if new_size > radius:
                break
            visit((*factors, tail[j]), new_size, j + 1)

    visit((), 1, 0)
    divisor_mass = defaultdict(Q)
    for factors, mass in supports.items():
        for size in range(len(factors) + 1):
            for subset in combinations(factors, size):
                divisor_mass[subset] += mass
    total = divisor_mass[()]
    root_weights = [
        (factors, (-1)**len(factors) * prod(p - 1 for p in factors) * weight / total)
        for factors, weight in divisor_mass.items()
    ]
    assert dict(root_weights)[()] == 1
    assert max(abs(weight) for _, weight in root_weights) == 1
    square = defaultdict(Q)
    for factors, weight in root_weights:
        square[factors] += weight**2
    for (first, left), (second, right) in combinations(root_weights, 2):
        square[tuple(sorted(set(first) | set(second)))] += 2 * left * right
    terms = (
        (tuple(reversed(subset + factors)), (-1)**len(subset) * weight)
        for size in range(len(head) + 1)
        for subset in combinations(head, size)
        for factors, weight in square.items() if weight
    )
    principal, conductors = grouped_weighted_conductors(terms)
    assert principal == prod(map(density, head)) / total
    return principal, conductors


def verify():
    left, right = WINDOWS[:2]
    cap, head, radius = 199, 2, 251
    conductors = selberg_conductors(screen_to(cap), head, radius)
    bound = directed_bound(left, right, cap, Q("0.025"), conductors, True)
    assert bound[0] < Q("0.141")
    print(f"First-window Selberg bound {float(bound[0]):.10f}, "
          f"principal {float(bound[2]):.10f}, residue {float(bound[3]):.10f}")


if __name__ == "__main__":
    verify()
