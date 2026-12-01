# Explicit ranges for Goldbach \((1+1.9)\)

This research manuscript studies even \(N=p+rq\), where \(p,q\) are prime, \(r\) is 1 or prime, and \(r^{10}\le q^9\).

Read the [paper](goldbach-one-nine.pdf) or its [LaTeX source](goldbach-one-nine.tex).

| Range | Result and assumptions |
| --- | --- |
| Even \(4\le N\le 4\,000\,000\,034\,359\,738\,368\) | Binary Goldbach. The published check reaches \(4\times10^{18}\). The two exact sieve runs in this repository cover the following 17,179,869,184 consecutive even integers. |
| \(42.83\le\log N\le43\) with one of 31 divisibility conditions | The low-range sieve argument assumes Dirichlet GRH. On combining with the binary interval, the count above \(4\times10^{18}\) through \(e^{43}\) is 69,897,013,622,239,825 even integers, about 19.20671155% of that interval. |
| Even \(\log N\ge9875\) | The analytic argument with rational interval certificates assumes Dirichlet GRH. It gives a lower bound of \(0.00000375\,C(N)N/(\log N)^2\) representations. |
| Even \(4600\le\log N\le10785\) | The bridge additionally requires a uniform one-sided estimate for the high-conductor part of the bad-semiprime subtraction. Section 5 of the paper states a sufficient bound. |

The general range immediately above the binary endpoint remains open in this approach. The verifier logs document the finite numerical and integer checks. The analytic inequalities in the companion derivations remain subject to independent review.

## Reproduce the computations

From the repository root, use Python 3.10 or newer with assertions enabled, and a C17 compiler available as `cc`.

```sh
python3 -B scripts/verify_chen_one_nine_smoothed.py
python3 -B scripts/verify_chen_one_nine_deeper_screen.py
python3 -B scripts/verify_chen_one_nine_middle_budget.py
python3 -B scripts/verify_chen_one_nine_bad_pair_density.py
python3 -B scripts/verify_chen_one_nine_low_medium_prefix.py
```

The first command checks six finite intervals and the upper ray. The second checks the 31 low-range conditions and their union count. The next two check the bridge budget and its conditional implications. The last repeats the general low-range diagnostic with a negative margin.

The direct check uses integer arithmetic throughout. Each of the following segments needs about 1.2 GB of memory, including the base sieve.

```sh
cc -O3 -std=c17 -Wall -Wextra -Werror -pedantic scripts/verify_goldbach_endpoint.c -o verify_goldbach_endpoint
./verify_goldbach_endpoint 4000000000000000000 4000000017179869184
./verify_goldbach_endpoint 4000000017179869184 4000000034359738368
```

Build the PDF with `tectonic goldbach-one-nine.tex`.

## Companion derivations

- [Low-range sieve and divisibility conditions](notes/chen_one_nine_deeper_screen.md)
- [General low-range diagnostic](notes/chen_one_nine_low_handoff.md)
- [Finite analytic intervals and the middle-range reduction](notes/chen_one_nine_finite_bridge.md)
- [Product-smoothing derivation](notes/chen_one_nine_smoothed_range.md)
- [Exact rational coefficients and interval parameters](candidate_results/chen_one_nine_finite_bridge.json)
- [Verification logs](verification/)

The unconditional eventual theorem and the published computational endpoint come from the following primary sources. [Li and Liu](https://arxiv.org/abs/2606.05224v2) · [Oliveira e Silva, Herzog and Pardi](https://doi.org/10.1090/S0025-5718-2013-02787-1)
