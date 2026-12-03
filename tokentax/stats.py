"""Small, dependency-free statistics used by the benchmark, gateway and analysis."""
from collections.abc import Iterable


def percentile(values: Iterable[float], q: float) -> float | None:
    """Nearest-rank percentile, q in [0, 1]. Returns None for no data."""
    ordered = sorted(values)
    if not ordered:
        return None
    rank = int(q * (len(ordered) - 1) + 0.5)
    return ordered[min(rank, len(ordered) - 1)]


def jain_index(values: Iterable[float | None]) -> float | None:
    """Jain's fairness index: 1.0 when everyone gets the same, 1/n when one gets all.

    Missing values (None) are skipped. Returns None when there is nothing to compare.
    """
    present = [v for v in values if v is not None]
    sum_of_squares = sum(v * v for v in present)
    if not present or sum_of_squares == 0:
        return None
    return sum(present) ** 2 / (len(present) * sum_of_squares)


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None
