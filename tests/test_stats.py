import pytest

from tokentax.stats import jain_index, mean, percentile


def test_percentile_uses_nearest_rank():
    values = [5, 1, 4, 2, 3]
    assert percentile(values, 0.0) == 1
    assert percentile(values, 0.5) == 3
    assert percentile(values, 1.0) == 5


def test_percentile_of_nothing_is_none():
    assert percentile([], 0.95) is None


def test_jain_index_is_one_when_everyone_gets_the_same():
    assert jain_index([10, 10, 10]) == pytest.approx(1.0)


def test_jain_index_is_one_over_n_when_one_gets_everything():
    assert jain_index([30, 0, 0]) == pytest.approx(1 / 3)


def test_jain_index_skips_missing_values():
    assert jain_index([10, None, 10]) == pytest.approx(1.0)


def test_jain_index_without_data_is_none():
    assert jain_index([]) is None
    assert jain_index([0, 0]) is None


def test_mean():
    assert mean([1, 2, 3]) == 2
    assert mean([]) is None
