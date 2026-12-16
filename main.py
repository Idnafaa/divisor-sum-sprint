"""Divisor sums for up to 128 integers below 2**62.

Strategy, per number: a deterministic Miller-Rabin test settles primes
outright; composites lose their small prime factors to one gcd against
a primorial (chunk products pinpoint which primes hit), perfect squares
split by their root, and whatever is left goes to Pollard-Brent.
Sigma then falls out of the prime-power factorisation.
"""

import os
import sys
from itertools import compress
from math import gcd, isqrt, prod

# Bases whose strong test is exact for every n < 2**64.
WITNESSES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
# Product of the primes up to 37: one gcd spots a tiny factor.
TINY = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
TINY_PRODUCT = prod(TINY)
# Small-factor stripping reaches this far; built on first use.
STRIP_LIMIT = 2000
_strip_table = None


def _build_strip_table():
    """(primorial, [(chunk product, chunk primes), ...]) below the limit."""
    sieve = bytearray(b"\x01") * STRIP_LIMIT
    sieve[:2] = b"\x00\x00"
    for i in range(2, isqrt(STRIP_LIMIT) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    primes = list(compress(range(STRIP_LIMIT), sieve))
    chunks = [
        (prod(primes[i : i + 50]), primes[i : i + 50])
        for i in range(0, len(primes), 50)
    ]
    return prod(primes), chunks


def is_prime(n):
    if n < 2:
        return False
    if gcd(n, TINY_PRODUCT) != 1:
        return n in TINY
    odd = n - 1
    twos = (odd & -odd).bit_length() - 1
    odd >>= twos
    for base in WITNESSES:
        base %= n
        if base == 0:
            continue
        x = pow(base, odd, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(twos - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _strip_small(m, bag):
    """Divide every prime factor below STRIP_LIMIT out of m into bag."""
    global _strip_table
    if _strip_table is None:
        _strip_table = _build_strip_table()
    primorial, chunks = _strip_table
    if gcd(m, primorial) == 1:
        return m
    for chunk_product, chunk_primes in chunks:
        if gcd(m, chunk_product) == 1:
            continue
        for p in chunk_primes:
            if p * p > m:
                return m
            if m % p == 0:
                exponent = 0
                while m % p == 0:
                    m //= p
                    exponent += 1
                bag[p] = bag.get(p, 0) + exponent
                if m == 1:
                    return m
    return m


def _brent_factor(n):
    """One nontrivial factor of composite n, Pollard-Brent style.

    Differences against the phase anchor accumulate into a single
    product, so a gcd is paid only every 192 steps.  A polynomial
    whose cycle closes without splitting n is abandoned for the
    next constant, which keeps crafted inputs factorable.
    """
    if n % 2 == 0:
        return 2
    constant = 1
    while True:
        y = constant + 2
        span = 1
        product = 1
        divisor = 1
        anchor = saved = 0
        while divisor == 1:
            anchor = y
            steps = span
            while steps:
                y = (y * y + constant) % n
                steps -= 1
            done = 0
            while done < span and divisor == 1:
                saved = y
                steps = 192 if span - done > 192 else span - done
                done += steps
                while steps:
                    y = (y * y + constant) % n
                    product = product * (anchor - y) % n
                    steps -= 1
                divisor = gcd(product, n)
            span <<= 1
        if divisor == n:
            divisor = 1
            while divisor == 1:
                saved = (saved * saved + constant) % n
                divisor = gcd(anchor - saved, n)
        if divisor < n:
            return divisor
        constant += 1


def _collect(m, bag):
    """Add the prime factorisation of m into bag {prime: exponent}."""
    if m == 1:
        return
    if is_prime(m):
        bag[m] = bag.get(m, 0) + 1
        return
    root = isqrt(m)
    if root * root == m:
        _collect(root, bag)
        _collect(root, bag)
        return
    reduced = _strip_small(m, bag)
    if reduced == 1:
        return
    if reduced != m:
        _collect(reduced, bag)
        return
    factor = _brent_factor(m)
    _collect(factor, bag)
    _collect(m // factor, bag)


def sigma(n):
    bag = {}
    _collect(n, bag)
    total = 1
    for prime, exponent in bag.items():
        total *= (pow(prime, exponent + 1) - 1) // (prime - 1)
    return total


def solve(values):
    seen = {}
    answers = []
    for value in values:
        answer = seen.get(value)
        if answer is None:
            answer = seen[value] = sigma(value)
        answers.append(str(answer))
    return "\n".join(answers) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        name = os.listdir(in_dir)[0]
        with open(os.path.join(in_dir, name), "rb") as handle:
            tokens = handle.read().split()
        out_path = os.path.join(out_dir, name.rsplit(".", 1)[0] + ".out")
    except (OSError, IndexError):
        tokens = sys.stdin.buffer.read().split()
        out_path = None
    if not tokens:
        return
    count = int(tokens[0])
    text = solve(map(int, tokens[1 : 1 + count]))
    if out_path is None:
        sys.stdout.write(text)
    else:
        with open(out_path, "w") as handle:
            handle.write(text)


if __name__ == "__main__":
    main()
