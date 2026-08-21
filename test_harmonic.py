from __future__ import annotations

import json
import re
import inspect
from dataclasses import FrozenInstanceError, replace
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

import src.chart as chart


VALID_PATTERNS = {
    "Gartley": (0.0, 100.0, 38.2, 83.2, 21.4),
    "Bat": (0.0, 100.0, 50.0, 80.0, 11.4),
    "Crab": (0.0, 100.0, 38.2, 92.893, -61.8),
}


def make_pivots(prices: tuple[float, ...]) -> tuple:
    labels = ("X", "A", "B", "C", "D")
    return tuple(
        chart._Pivot(position=index * 5, price=price, label=label)
        for index, (price, label) in enumerate(zip(prices, labels))
    )


def endpoint_geometry(pattern: str, ad_xa: float) -> tuple:
    fixed = {
        "Gartley": (0.0, 100.0, 38.2, 83.2),
        "Bat": (0.0, 100.0, 50.0, 80.0),
        "Crab": (0.0, 100.0, 38.2, 92.893),
    }
    x, a, b, c = fixed[pattern]
    direction = 1.0 if a > x else -1.0
    d = a - direction * ad_xa * abs(a - x)
    return make_pivots((x, a, b, c, d))


def test_harmonic_match_canonicalizes_and_copies_mapping_ratios() -> None:
    pivot = chart._Pivot(position=1, price=2.0, label="X")
    source = {"ad_xa": 0.786, "ab_xa": 0.618}
    match = chart._HarmonicMatch(
        name="Gartley",
        family="xabcd",
        pivots=(pivot,),
        ratios=source,
        score=0.0,
    )

    source["ad_xa"] = 999.0

    assert match.ratios == (("ad_xa", 0.786), ("ab_xa", 0.618))
    assert isinstance(match.ratios, tuple)


def test_harmonic_match_canonicalizes_and_copies_pair_sequence() -> None:
    source = [["ad_xa", 0.786], ["ab_xa", 0.618]]
    match = chart._HarmonicMatch("Gartley", "xabcd", (), source, 0.0)

    source[0][1] = 999.0

    assert match.ratios == (("ad_xa", 0.786), ("ab_xa", 0.618))
    with pytest.raises(TypeError):
        match.ratios[0] = ("ad_xa", 999.0)


def test_harmonic_value_objects_remain_frozen() -> None:
    pivot = chart._Pivot(position=1, price=2.0, label="X")
    match = chart._HarmonicMatch("Gartley", "xabcd", (pivot,), (), 0.0)

    with pytest.raises(FrozenInstanceError):
        pivot.price = 3.0
    with pytest.raises(FrozenInstanceError):
        match.score = 1.0


@pytest.mark.parametrize(
    "ratios",
    (
        (("ad_xa", 0.786), ("ad_xa", 0.800)),
        ((1, 0.786),),
        (("ad_xa", True),),
        (("ad_xa", "0.786"),),
        (("ad_xa", np.nan),),
        (("ad_xa", np.inf),),
        (("ad_xa", 0.786, "extra"),),
        ("not-a-pair",),
    ),
)
def test_harmonic_match_rejects_invalid_ratios(ratios) -> None:
    with pytest.raises((TypeError, ValueError)):
        chart._HarmonicMatch("Gartley", "xabcd", (), ratios, 0.0)


def test_safe_ratio_accepts_finite_values_and_rejects_invalid_denominators() -> None:
    assert chart._safe_ratio(3.0, 2.0) == pytest.approx(1.5)
    assert chart._safe_ratio(-3.0, 2.0) == pytest.approx(1.5)
    assert chart._safe_ratio(np.nan, 2.0) is None
    assert chart._safe_ratio(2.0, np.inf) is None
    assert chart._safe_ratio(2.0, 0.0) is None
    assert chart._safe_ratio(2.0, 1e-12) is None
    assert chart._safe_ratio(1e308, 1e-9) is None


def test_validate_pivots_checks_labels_time_finiteness_null_legs_and_alternation() -> None:
    labels = ("X", "A", "B", "C", "D")
    valid = make_pivots(VALID_PATTERNS["Gartley"])
    assert chart._validate_pivots(valid, labels)

    wrong_label = list(valid)
    wrong_label[2] = replace(wrong_label[2], label="Q")
    assert not chart._validate_pivots(wrong_label, labels)

    duplicate_time = list(valid)
    duplicate_time[2] = replace(duplicate_time[2], position=duplicate_time[1].position)
    assert not chart._validate_pivots(duplicate_time, labels)

    decreasing_time = list(valid)
    decreasing_time[2] = replace(decreasing_time[2], position=1)
    assert not chart._validate_pivots(decreasing_time, labels)

    bool_time = list(valid)
    bool_time[0] = replace(bool_time[0], position=False)
    assert not chart._validate_pivots(bool_time, labels)

    numpy_bool_time = list(valid)
    numpy_bool_time[0] = replace(numpy_bool_time[0], position=np.bool_(False))
    assert not chart._validate_pivots(numpy_bool_time, labels)

    numpy_int_time = tuple(
        replace(pivot, position=np.int64(pivot.position)) for pivot in valid
    )
    assert chart._validate_pivots(numpy_int_time, labels)

    non_finite = list(valid)
    non_finite[2] = replace(non_finite[2], price=np.nan)
    assert not chart._validate_pivots(non_finite, labels)

    assert not chart._validate_pivots(make_pivots((0, 100, 100, 80, 20)), labels)
    assert not chart._validate_pivots(make_pivots((0, 100, 80, 70, 20)), labels)


def test_validate_pivots_requires_exactly_five_xabcd_points() -> None:
    valid = make_pivots(VALID_PATTERNS["Gartley"])
    four = valid[:4]
    six = valid + (chart._Pivot(25, 10.0, "E"),)
    wrong_labels = tuple(
        replace(pivot, label=label) for pivot, label in zip(valid, ("X", "A", "Q", "C", "D"))
    )

    assert not chart._validate_pivots(four, ("X", "A", "B", "C"))
    assert not chart._validate_pivots(six, ("X", "A", "B", "C", "D", "E"))
    assert not chart._validate_pivots(wrong_labels, ("X", "A", "Q", "C", "D"))
    assert chart._validate_pivots(valid, ("X", "A", "B", "C", "D"))


def test_ranges_and_anchors_are_inclusive_but_require_valid_tolerance() -> None:
    assert chart._in_range(0.382, 0.382, 0.886)
    assert chart._in_range(0.886, 0.382, 0.886)
    assert not chart._in_range(np.nextafter(0.382, -np.inf), 0.382, 0.886)
    assert not chart._in_range(np.nextafter(0.886, np.inf), 0.382, 0.886)
    assert not chart._in_range(np.nan, 0.382, 0.886)

    assert chart._near_anchor(0.766, 0.786, 0.020)
    assert chart._near_anchor(0.806, 0.786, 0.020)
    assert not chart._near_anchor(np.nextafter(0.766, -np.inf), 0.786, 0.020)
    assert not chart._near_anchor(np.nextafter(0.806, np.inf), 0.786, 0.020)
    assert not chart._near_anchor(0.786, 0.786, 0.0)
    assert not chart._near_anchor(0.786, 0.786, -0.01)


def test_multiple_anchor_penalty_uses_calculated_minimax_normalizer() -> None:
    anchors = (2.618, 3.140, 3.618)
    bounds = (2.240, 3.618)
    expected_normalizer = max(
        2.618 - 2.240,
        (3.140 - 2.618) / 2,
        (3.618 - 3.140) / 2,
        3.618 - 3.618,
    )

    assert chart._anchor_normalizer(anchors, bounds) == pytest.approx(expected_normalizer)
    assert chart._clamped_penalty(2.618, anchors, bounds) == 0.0
    assert chart._clamped_penalty(2.240, anchors, bounds) == 1.0
    midpoint = (2.618 + 3.140) / 2
    assert chart._clamped_penalty(midpoint, anchors, bounds) == pytest.approx(
        ((3.140 - 2.618) / 2) / expected_normalizer
    )
    assert chart._clamped_penalty(99.0, anchors, bounds) == 1.0
    assert chart._clamped_penalty(np.nan, anchors, bounds) is None
    assert chart._clamped_penalty(2.618, (), bounds) is None
    assert chart._clamped_penalty(2.618, anchors, (2.618, 2.618)) is None
    assert chart._anchor_normalizer((2.0, 3.0), (2.5, 3.5)) is None


def test_weighted_score_is_finite_clamped_and_missing_component_scores_worst() -> None:
    assert chart._weighted_score(((0.0, 1.0), (0.0, 2.0))) == 0.0
    assert chart._weighted_score(((1.0, 1.0), (1.0, 2.0))) == 1.0
    assert chart._weighted_score(((-1.0, 1.0), (3.0, 1.0))) == pytest.approx(0.5)
    assert chart._weighted_score(((None, 1.0), (0.0, 1.0))) == pytest.approx(0.5)
    assert chart._weighted_score(()) is None
    assert chart._weighted_score(((0.0, -1.0),)) is None
    assert chart._weighted_score(((0.0, np.inf),)) is None
    assert chart._weighted_score(((np.nan, 1.0),)) is None


@pytest.mark.parametrize("pattern, prices", VALID_PATTERNS.items())
def test_retracement_patterns_have_reachable_bullish_and_bearish_geometries(
    pattern: str, prices: tuple[float, ...]
) -> None:
    bullish = chart._validate_retracement_pattern(make_pivots(prices), pattern)
    bearish = chart._validate_retracement_pattern(
        make_pivots(tuple(-price for price in prices)), pattern
    )

    assert bullish is not None
    assert bearish is not None
    assert bullish.name == bearish.name == pattern
    assert bullish.family == bearish.family == "xabcd"
    assert np.isfinite(bullish.score)
    assert 0.0 <= bullish.score <= 1.0
    assert all(np.isfinite(value) for _, value in bullish.ratios)


@pytest.mark.parametrize(
    ("pattern", "anchor", "tolerance"),
    (("Gartley", 0.786, 0.020), ("Bat", 0.886, 0.020), ("Crab", 1.618, 0.030)),
)
def test_ad_xa_endpoint_accepts_inside_and_rejects_outside_project_tolerance(
    pattern: str, anchor: float, tolerance: float
) -> None:
    margin = 1e-8
    assert chart._validate_retracement_pattern(
        endpoint_geometry(pattern, anchor - tolerance + margin), pattern
    )
    assert chart._validate_retracement_pattern(
        endpoint_geometry(pattern, anchor + tolerance - margin), pattern
    )
    assert chart._validate_retracement_pattern(
        endpoint_geometry(pattern, anchor - tolerance - margin), pattern
    ) is None
    assert chart._validate_retracement_pattern(
        endpoint_geometry(pattern, anchor + tolerance + margin), pattern
    ) is None


@pytest.mark.parametrize(
    ("pattern", "expected_ad_xa", "expected_xd_xa"),
    (("Gartley", 0.786, 0.214), ("Bat", 0.886, 0.114), ("Crab", 1.618, 0.618)),
)
def test_patterns_store_ad_xa_and_do_not_classify_with_xd_xa(
    pattern: str, expected_ad_xa: float, expected_xd_xa: float
) -> None:
    prices = VALID_PATTERNS[pattern]
    match = chart._validate_retracement_pattern(make_pivots(prices), pattern)

    assert match is not None
    ratios = dict(match.ratios)
    assert ratios["ad_xa"] == pytest.approx(expected_ad_xa)
    assert "xd_xa" not in ratios
    assert abs(prices[-1] - prices[0]) / abs(prices[1] - prices[0]) == pytest.approx(
        expected_xd_xa
    )


def test_legacy_gartley_xd_xa_geometry_is_rejected() -> None:
    old_gartley = make_pivots((0.0, 100.0, 38.2, 83.2, 78.6))
    assert chart._validate_retracement_pattern(old_gartley, "Gartley") is None


@pytest.mark.parametrize(
    ("pattern", "prices"),
    (
        ("Bat", (0.0, 100.0, 50.0, 95.0, 88.6)),
        ("Crab", (0.0, 100.0, 38.2, 92.893, -161.8)),
    ),
)
def test_legacy_bat_and_crab_xd_xa_geometries_are_rejected(
    pattern: str, prices: tuple[float, ...]
) -> None:
    assert abs(prices[-1] - prices[0]) / abs(prices[1] - prices[0]) == pytest.approx(
        0.886 if pattern == "Bat" else 1.618
    )
    assert chart._validate_retracement_pattern(make_pivots(prices), pattern) is None


@pytest.mark.parametrize(
    (
        "pattern",
        "r_bounds",
        "s_bounds",
        "t_bounds",
        "expected_max_xd_xa",
        "legacy_minimum",
    ),
    (
        (
            "Gartley",
            (0.59946, 0.63654),
            (0.382, 0.886),
            (1.130, 1.618),
            0.3707708164,
            0.568,
        ),
        (
            "Bat",
            (0.382, 0.500),
            (0.382, 0.886),
            (1.618, 2.618),
            0.527818968,
            0.836,
        ),
        (
            "Crab",
            (0.382, 0.618),
            (0.382, 0.886),
            (2.240, 3.618),
            1.051480664,
            1.568,
        ),
    ),
)
def test_legacy_xd_xa_target_is_outside_mathematically_reachable_range(
    pattern: str,
    r_bounds: tuple[float, float],
    s_bounds: tuple[float, float],
    t_bounds: tuple[float, float],
    expected_max_xd_xa: float,
    legacy_minimum: float,
) -> None:
    del pattern  # The id documents which explicit classical bounds are evaluated.
    r_min, r_max = r_bounds
    s_min, s_max = s_bounds
    t_min, t_max = t_bounds

    y_min = r_min * (1.0 + s_min * (t_min - 1.0))
    y_max = r_max * (1.0 + s_max * (t_max - 1.0))
    max_xd_xa = max(abs(1.0 - y_min), abs(1.0 - y_max))

    assert max_xd_xa == pytest.approx(expected_max_xd_xa)
    assert max_xd_xa < legacy_minimum


def test_mathematically_possible_wrong_ad_xa_is_rejected() -> None:
    wrong_endpoint = make_pivots((0.0, 100.0, 38.2, 83.2, 30.0))
    xa, ab, bc, cd = np.abs(np.diff([pivot.price for pivot in wrong_endpoint]))
    assert 0.382 <= bc / ab <= 0.886
    assert 1.130 <= cd / bc <= 1.618
    assert abs(wrong_endpoint[-1].price - wrong_endpoint[1].price) / xa == 0.700
    assert chart._validate_retracement_pattern(wrong_endpoint, "Gartley") is None


@pytest.mark.parametrize(
    ("pattern", "prices", "expected_ad_xa"),
    (
        ("Bat", (0.0, 100.0, 50.0, 80.0, 20.0), 0.800),
        ("Crab", (0.0, 100.0, 38.2, 92.893, -50.0), 1.500),
    ),
)
def test_bat_and_crab_reject_wrong_ad_xa_with_valid_internal_ratios(
    pattern: str, prices: tuple[float, ...], expected_ad_xa: float
) -> None:
    xa, ab, bc, cd = np.abs(np.diff(prices))
    spec = chart._RETRACEMENT_SPECS[pattern]

    assert chart._in_range(ab / xa, *spec["ranges"]["ab_xa"])
    assert chart._in_range(bc / ab, *spec["ranges"]["bc_ab"])
    assert chart._in_range(cd / bc, *spec["ranges"]["cd_bc"])
    assert abs(prices[-1] - prices[1]) / xa == pytest.approx(expected_ad_xa)
    assert chart._validate_retracement_pattern(make_pivots(prices), pattern) is None


@pytest.mark.parametrize("pattern", ("Gartley", "Bat", "Crab"))
def test_every_documented_range_has_inclusive_and_immediate_exterior_boundaries(
    pattern: str,
) -> None:
    for lower, upper in chart._RETRACEMENT_SPECS[pattern]["ranges"].values():
        assert chart._in_range(lower, lower, upper)
        assert chart._in_range(upper, lower, upper)
        assert not chart._in_range(np.nextafter(lower, -np.inf), lower, upper)
        assert not chart._in_range(np.nextafter(upper, np.inf), lower, upper)


def test_retracement_specifications_match_documented_project_values() -> None:
    assert chart._RETRACEMENT_SPECS["Gartley"]["ranges"] == {
        "ab_xa": (0.618 * 0.97, 0.618 * 1.03),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (1.130, 1.618),
    }
    assert chart._RETRACEMENT_SPECS["Bat"]["ranges"] == {
        "ab_xa": (0.382, 0.500),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (1.618, 2.618),
    }
    assert chart._RETRACEMENT_SPECS["Crab"]["ranges"] == {
        "ab_xa": (0.382, 0.618),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (2.240, 3.618),
    }


def test_crab_cd_bc_is_a_continuous_project_interval_with_score_only_anchors() -> None:
    spec = chart._RETRACEMENT_SPECS["Crab"]
    lower, upper = spec["ranges"]["cd_bc"]
    anchors, score_bounds = spec["score_components"]["cd_bc"]

    assert (lower, upper) == (2.240, 3.618)
    assert score_bounds == (lower, upper)
    assert anchors == (2.618, 3.140, 3.618)
    assert chart._in_range(2.900, lower, upper)
    assert chart._clamped_penalty(2.900, anchors, score_bounds) > 0.0


@pytest.mark.parametrize("pattern", ("Gartley", "Bat", "Crab"))
def test_dispatch_returns_the_valid_retracement_pattern(pattern: str) -> None:
    pivots = make_pivots(VALID_PATTERNS[pattern])

    matches = chart._dispatch_retracement_validators(pivots)

    assert tuple(match.name for match in matches) == (pattern,)


@pytest.mark.parametrize("pattern", ("Gartley", "Bat", "Crab"))
def test_dispatch_preserves_xabcd_family(pattern: str) -> None:
    pivots = make_pivots(VALID_PATTERNS[pattern])

    matches = chart._dispatch_retracement_validators(pivots)

    assert matches
    assert all(match.family == "xabcd" for match in matches)


def test_dispatch_returns_empty_tuple_for_invalid_geometry() -> None:
    invalid = make_pivots((0.0, 100.0, 99.0, 98.0, 21.4))

    assert chart._dispatch_retracement_validators(invalid) == ()


def test_dispatch_does_not_let_score_compensate_for_mandatory_criteria() -> None:
    invalid_internal_ratios = make_pivots((0.0, 100.0, 99.0, 99.5, 21.4))

    assert chart._dispatch_retracement_validators(invalid_internal_ratios) == ()


def test_dispatch_calls_only_configured_patterns_in_fixed_order(monkeypatch) -> None:
    pivots = make_pivots(VALID_PATTERNS["Gartley"])
    calls = []

    def fake_validator(received_pivots, pattern_name):
        calls.append(pattern_name)
        return chart._HarmonicMatch(
            name=pattern_name,
            family="xabcd",
            pivots=tuple(received_pivots),
            ratios=(),
            score=0.5,
        )

    monkeypatch.setattr(chart, "_validate_retracement_pattern", fake_validator)

    matches = chart._dispatch_retracement_validators(pivots)

    assert calls == ["Gartley", "Bat", "Crab"]
    assert tuple(match.name for match in matches) == ("Gartley", "Bat", "Crab")


def make_match(
    name: str = "Gartley",
    *,
    positions: tuple[int, ...] = (0, 5, 10, 15, 20),
    prices: tuple[float, ...] = VALID_PATTERNS["Gartley"],
    family: str = "xabcd",
    score: float = 0.5,
    ratios=(("ab_xa", 0.618),),
) -> chart._HarmonicMatch:
    pivots = tuple(
        chart._Pivot(position, price, label)
        for position, price, label in zip(
            positions, prices, ("X", "A", "B", "C", "D")
        )
    )
    return chart._HarmonicMatch(name, family, pivots, ratios, score)


def test_deduplicate_same_key_keeps_lowest_score_and_does_not_mutate_input() -> None:
    worse = make_match(score=0.8)
    better = make_match(score=0.2)
    matches = (worse, better)

    result = chart._deduplicate_harmonic_matches(matches)

    assert matches == (worse, better)
    assert result == (better,)
    assert isinstance(result, tuple)


def test_deduplicate_equal_score_keeps_lexicographically_smallest_ratios() -> None:
    larger = make_match(ratios=(("z", 0.1),))
    smaller = make_match(ratios=(("a", 0.9),))

    assert chart._deduplicate_harmonic_matches((larger, smaller)) == (smaller,)


def test_deduplicate_preserves_different_names_and_positions_deterministically() -> None:
    later = make_match(positions=(30, 35, 40, 45, 50))
    bat = make_match(
        "Bat", prices=VALID_PATTERNS["Bat"], ratios=(("ab_xa", 0.5),)
    )
    earlier = make_match()

    result = chart._deduplicate_harmonic_matches((later, bat, earlier))

    assert result == (bat, earlier, later)


@pytest.mark.parametrize(
    "invalid_match",
    [
        make_match("Unknown"),
        make_match(family="other"),
        make_match(score=True),
        make_match(score=float("nan")),
        make_match(score=float("inf")),
        make_match(score=-0.01),
        make_match(score=1.01),
        make_match(positions=(0, 5, 5, 15, 20)),
    ],
)
def test_deduplicate_discards_invalid_matches(invalid_match) -> None:
    valid = make_match()

    assert chart._deduplicate_harmonic_matches((invalid_match, valid)) == (valid,)


def test_deduplicate_discards_non_match_values() -> None:
    valid = make_match()

    assert chart._deduplicate_harmonic_matches((None, "Gartley", valid)) == (valid,)


def test_deduplicate_discards_match_with_noncanonical_ratios() -> None:
    invalid = make_match()
    object.__setattr__(invalid, "ratios", [("ab_xa", 0.618)])

    assert chart._deduplicate_harmonic_matches((invalid,)) == ()


def _tampered_match(case: str) -> chart._HarmonicMatch:
    match = make_match()
    if case in {"none", "text", "list", "empty", "non_pivot"}:
        replacements = {
            "none": None,
            "text": "XABCD",
            "list": list(match.pivots),
            "empty": (),
            "non_pivot": (*match.pivots[:4], object()),
        }
        object.__setattr__(match, "pivots", replacements[case])
        return match

    pivot_index = 2 if case == "unordered_position" else (
        1 if case == "duplicate_position" else 0
    )
    pivot = match.pivots[pivot_index]
    field, value = {
        "bad_label": ("label", 123),
        "none_position": ("position", None),
        "bool_position": ("position", True),
        "numpy_bool_position": ("position", np.bool_(False)),
        "negative_position": ("position", -1),
        "duplicate_position": ("position", match.pivots[0].position),
        "unordered_position": ("position", 4),
        "string_price": ("price", "100"),
        "bool_price": ("price", True),
        "nan_price": ("price", float("nan")),
        "infinite_price": ("price", float("inf")),
        "huge_price": ("price", 10**400),
    }[case]
    object.__setattr__(pivot, field, value)
    return match


@pytest.mark.parametrize(
    "case",
    [
        "none", "text", "list", "empty", "non_pivot", "bad_label",
        "none_position", "bool_position", "numpy_bool_position", "negative_position",
        "duplicate_position", "unordered_position", "string_price",
        "bool_price", "nan_price", "infinite_price", "huge_price",
    ],
)
def test_tampered_pivots_are_rejected_without_mutation(case: str) -> None:
    match = _tampered_match(case)
    before = repr(match)

    assert chart._is_selectable_harmonic_match(match) is False
    assert chart._deduplicate_harmonic_matches((match,)) == ()
    assert chart._select_harmonic_match((match,)) is None
    assert repr(match) == before


@pytest.mark.parametrize(
    "ratios",
    [
        [("ab_xa", 0.618)],
        ((1, 0.618),),
        (("ab_xa", 0.618), ("ab_xa", 0.5)),
        (("ab_xa", True),),
        (("ab_xa", float("nan")),),
        (("ab_xa", float("inf")),),
        (("ab_xa",),),
    ],
)
def test_tampered_ratios_are_rejected_without_mutation(ratios) -> None:
    match = make_match()
    object.__setattr__(match, "ratios", ratios)
    before = repr(match)

    assert chart._is_selectable_harmonic_match(match) is False
    assert chart._deduplicate_harmonic_matches((match,)) == ()
    assert chart._select_harmonic_match((match,)) is None
    assert repr(match) == before


def test_normal_match_remains_selectable() -> None:
    assert chart._is_selectable_harmonic_match(make_match()) is True


def test_deduplication_and_selection_are_stable_across_permutations() -> None:
    worse = make_match(score=0.8)
    better = make_match(score=0.2)
    recent = make_match(positions=(30, 35, 40, 45, 50), score=0.9)
    collection = (worse, better, recent)

    deduplicated = {
        chart._deduplicate_harmonic_matches(order)
        for order in permutations(collection)
    }
    selected = {
        chart._select_harmonic_match(order)
        for order in permutations(collection)
    }

    assert deduplicated == {(better, recent)}
    assert selected == {recent}


def full_ratio_match(**kwargs):
    kwargs.setdefault("ratios", (("ab_xa", .618), ("bc_ab", .728), ("cd_bc", 1.373), ("ad_xa", .786)))
    return make_match(**kwargs)


def test_harmonic_ratio_map_returns_independent_copy_and_preserves_extra_keys() -> None:
    match = full_ratio_match(ratios=(("ab_xa",.618),("bc_ab",.728),("cd_bc",1.373),("ad_xa",.786),("extra",.5)))
    result = chart._harmonic_ratio_map(match)
    assert result == {"ab_xa":.618,"bc_ab":.728,"cd_bc":1.373,"ad_xa":.786,"extra":.5}
    result["ab_xa"] = 0.0
    assert match.ratios[0] == ("ab_xa", .618)


@pytest.mark.parametrize("missing", ["ab_xa","bc_ab","cd_bc","ad_xa"])
def test_harmonic_ratio_map_requires_every_semantic_ratio(missing) -> None:
    ratios=tuple(pair for pair in full_ratio_match().ratios if pair[0] != missing)
    assert chart._harmonic_ratio_map(make_match(ratios=ratios)) is None


@pytest.mark.parametrize("ratios", [
    (("ab_xa",.6),("ab_xa",.7),("bc_ab",.7),("cd_bc",1.3),("ad_xa",.786)),
    (("ab_xa",True),("bc_ab",.7),("cd_bc",1.3),("ad_xa",.786)),
    (("ab_xa",float("nan")),("bc_ab",.7),("cd_bc",1.3),("ad_xa",.786)),
    (("ab_xa",float("inf")),("bc_ab",.7),("cd_bc",1.3),("ad_xa",.786)),
    (("ab_xa",10**400),("bc_ab",.7),("cd_bc",1.3),("ad_xa",.786)),
])
def test_harmonic_ratio_map_rejects_invalid_adulterated_ratios(ratios) -> None:
    match=full_ratio_match(); object.__setattr__(match,"ratios",ratios)
    assert chart._harmonic_ratio_map(match) is None


def test_harmonic_ratio_map_rejects_unselectable_match() -> None:
    assert chart._harmonic_ratio_map(make_match("Unknown", ratios=full_ratio_match().ratios)) is None


def visible_frame(length=21):
    return pd.DataFrame(index=pd.date_range("2025-01-01", periods=length, freq="h"))


@pytest.mark.parametrize("prices,color", [
    (VALID_PATTERNS["Gartley"], "green"),
    (tuple(-p for p in VALID_PATTERNS["Gartley"]), "red"),
])
def test_add_harmonic_draws_exact_bullish_or_bearish_contract(prices, color) -> None:
    fig=chart.go.Figure(); match=full_ratio_match(prices=prices)
    chart._add_harmonic_to_chart(fig,match,visible_frame(),0)
    traces=[t for t in fig.data if t.meta and t.meta["role"]=="harmonic-xabcd"]
    legs=[a for a in fig.layout.annotations if a.name=="harmonic-leg"]
    summaries=[a for a in fig.layout.annotations if a.name=="harmonic-summary"]
    assert len(traces)==1 and traces[0].line.color==color
    assert traces[0].mode=="lines+markers"
    assert tuple(traces[0].customdata)==("X","A","B","C","D")
    assert [a.text for a in legs]==["XA 1.000","AB/XA 0.618","BC/AB 0.728","CD/BC 1.373"]
    assert len(summaries)==1 and summaries[0].text=="Gartley — qualidade estrutural 50,0%"


@pytest.mark.parametrize("score,text", [(0.0,"100,0%"),(.375,"62,5%"),(1.0,"0,0%")])
def test_add_harmonic_quality_is_clamped_and_locale_independent(score,text) -> None:
    fig=chart.go.Figure(); chart._add_harmonic_to_chart(fig,full_ratio_match(score=score),visible_frame(),0)
    summary=next(a for a in fig.layout.annotations if a.name=="harmonic-summary")
    assert text in summary.text


@pytest.mark.parametrize("offset", [True,-1,100])
def test_invalid_harmonic_window_or_offset_does_not_mutate_figure(offset) -> None:
    fig=chart.go.Figure(); fig.add_scatter(x=[1],y=[1],meta={"role":"other"}); fig.add_annotation(x=1,y=1,text="other",name="other")
    before=fig.to_json()
    chart._add_harmonic_to_chart(fig,full_ratio_match(),visible_frame(),offset)
    assert fig.to_json()==before


def test_invalid_harmonic_ratio_or_score_does_not_mutate_figure() -> None:
    for mutate in ("ratios","score","price"):
        fig=chart.go.Figure(); match=full_ratio_match()
        if mutate=="price": object.__setattr__(match.pivots[0],"price",float("nan"))
        else: object.__setattr__(match,mutate,() if mutate=="ratios" else float("nan"))
        chart._add_harmonic_to_chart(fig,match,visible_frame(),0)
        assert not fig.data and not fig.layout.annotations


def test_add_harmonic_draws_crab_family() -> None:
    match=full_ratio_match(name="Crab",prices=VALID_PATTERNS["Crab"],ratios=(("ab_xa",.382),("bc_ab",.886),("cd_bc",2.618),("ad_xa",1.618)))
    fig=chart.go.Figure(); chart._add_harmonic_to_chart(fig,match,visible_frame(),0)
    assert fig.data[0].meta=={"role":"harmonic-xabcd","pattern":"Crab","family":"xabcd"}


def test_select_harmonic_prefers_latest_d_over_perfect_old_score() -> None:
    old = make_match(score=0.0)
    recent = make_match(positions=(30, 35, 40, 45, 50), score=1.0)

    assert chart._select_harmonic_match((old, recent)) is recent


def test_select_harmonic_uses_score_only_when_d_is_equal() -> None:
    worse = make_match(positions=(1, 6, 11, 16, 20), score=0.7)
    better = make_match(positions=(0, 5, 10, 15, 20), score=0.2)

    assert chart._select_harmonic_match((worse, better)) is better


def test_select_harmonic_uses_pattern_priority_after_d_and_score() -> None:
    crab = make_match(
        "Crab", prices=VALID_PATTERNS["Crab"], score=0.4, ratios=(("r", 0.3),)
    )
    gartley = make_match(score=0.4)

    assert chart._select_harmonic_match((crab, gartley)) is gartley


def test_select_harmonic_final_tiebreakers_are_deterministic() -> None:
    later_positions = make_match(positions=(1, 6, 11, 16, 20), ratios=(("a", 0.1),))
    larger_ratios = make_match(ratios=(("z", 0.1),))
    smaller_ratios = make_match(ratios=(("a", 0.1),))

    assert chart._select_harmonic_match((later_positions, smaller_ratios)) is smaller_ratios
    assert chart._select_harmonic_match((larger_ratios, smaller_ratios)) is smaller_ratios


def test_select_harmonic_empty_and_invalid_inputs_return_none() -> None:
    assert chart._select_harmonic_match(()) is None
    assert chart._select_harmonic_match((make_match("Unknown"), None)) is None


def test_select_harmonic_does_not_call_deduplication(monkeypatch) -> None:
    candidate = make_match()
    monkeypatch.setattr(
        chart,
        "_deduplicate_harmonic_matches",
        lambda matches: pytest.fail("selector must not deduplicate"),
    )

    assert chart._select_harmonic_match((candidate, candidate)) is candidate


def test_select_harmonic_direction_does_not_change_temporal_precedence() -> None:
    bullish_old = make_match(score=0.0)
    bearish_prices = tuple(-price for price in VALID_PATTERNS["Gartley"])
    bearish_recent = make_match(
        positions=(30, 35, 40, 45, 50), prices=bearish_prices, score=0.9
    )

    assert chart._select_harmonic_match((bullish_old, bearish_recent)) is bearish_recent


def test_build_harmonic_candidates_runs_pipeline_in_exact_order(monkeypatch) -> None:
    frame = make_swing_frame(6)
    swings = tuple(chart._Swing(i, price, kind) for i, price, kind in (
        (0, 0.0, "L"), (1, 100.0, "H"), (2, 38.2, "L"),
        (3, 83.2, "H"), (4, 21.4, "L"),
    ))
    window = make_pivots(VALID_PATTERNS["Gartley"])
    match = make_match()
    calls = []
    monkeypatch.setattr(chart, "_collect_raw_swings", lambda *args: calls.append("collect") or swings)
    monkeypatch.setattr(chart, "_minimum_swing_move", lambda *args: calls.append("atr") or None)
    monkeypatch.setattr(chart, "_reduce_alternating_swings", lambda *args: calls.append("reduce") or swings)
    monkeypatch.setattr(chart, "_label_xabcd", lambda *args: calls.append("label") or (window,))
    monkeypatch.setattr(chart, "_dispatch_retracement_validators", lambda pivots: calls.append("dispatch") or (match,))
    monkeypatch.setattr(chart, "_deduplicate_harmonic_matches", lambda matches: calls.append("deduplicate") or matches)

    assert chart._build_harmonic_candidates(frame, [1, 3], [0, 2, 4]) == (match,)
    assert calls == ["collect", "atr", "reduce", "label", "dispatch", "deduplicate"]


def test_build_harmonic_candidates_dispatches_once_per_complete_window(monkeypatch) -> None:
    frame = make_swing_frame(7)
    windows = (make_pivots(VALID_PATTERNS["Gartley"]), make_pivots(VALID_PATTERNS["Bat"]))
    calls = []
    monkeypatch.setattr(chart, "_collect_raw_swings", lambda *args: ())
    monkeypatch.setattr(chart, "_minimum_swing_move", lambda *args: None)
    monkeypatch.setattr(chart, "_reduce_alternating_swings", lambda *args: ())
    monkeypatch.setattr(chart, "_label_xabcd", lambda *args: windows)
    monkeypatch.setattr(chart, "_dispatch_retracement_validators", lambda pivots: calls.append(pivots) or ())

    assert chart._build_harmonic_candidates(frame, (), ()) == ()
    assert calls == list(windows)


def test_build_harmonic_candidates_real_gartley_pipeline_without_atr() -> None:
    prices = VALID_PATTERNS["Gartley"]
    frame = pd.DataFrame({"High": prices, "Low": prices})

    result = chart._build_harmonic_candidates(frame, [1, 3], [0, 2, 4])

    assert len(result) == 1
    assert result[0].name == "Gartley"
    assert tuple(pivot.position for pivot in result[0].pivots) == (0, 1, 2, 3, 4)


def test_build_harmonic_candidates_empty_or_fewer_than_five_swings() -> None:
    empty = pd.DataFrame(columns=["High", "Low"])
    short = make_swing_frame(4)

    assert chart._build_harmonic_candidates(empty, (), ()) == ()
    assert chart._build_harmonic_candidates(short, [1, 3], [0, 2]) == ()


def test_build_harmonic_candidates_keeps_complete_pattern_before_invalid_suffix() -> None:
    prices = (*VALID_PATTERNS["Gartley"], 60.0)
    frame = pd.DataFrame({"High": prices, "Low": prices})

    result = chart._build_harmonic_candidates(frame, [1, 3, 5], [0, 2, 4])

    assert any(tuple(p.position for p in match.pivots) == (0, 1, 2, 3, 4) for match in result)


def test_build_harmonic_candidates_positive_atr_can_reduce_below_five() -> None:
    prices = VALID_PATTERNS["Gartley"]
    frame = pd.DataFrame({"High": prices, "Low": prices, "ATR": [500.0] * 5})

    assert chart._build_harmonic_candidates(frame, [1, 3], [0, 2, 4]) == ()


def test_build_harmonic_candidates_limits_matches_to_last_200_rows() -> None:
    frame = pd.DataFrame({"High": [50.0] * 205, "Low": [50.0] * 205})
    for offset, price in enumerate(VALID_PATTERNS["Gartley"], start=200):
        frame.loc[offset, ["High", "Low"]] = price

    result = chart._build_harmonic_candidates(
        frame, [1, 201, 203], [0, 200, 202, 204]
    )

    assert len(result) == 1
    assert tuple(p.position for p in result[0].pivots) == (200, 201, 202, 203, 204)


def test_build_harmonic_candidates_applies_deduplication(monkeypatch) -> None:
    frame = make_swing_frame(5)
    match = make_match()
    monkeypatch.setattr(chart, "_collect_raw_swings", lambda *args: ())
    monkeypatch.setattr(chart, "_minimum_swing_move", lambda *args: None)
    monkeypatch.setattr(chart, "_reduce_alternating_swings", lambda *args: ())
    monkeypatch.setattr(chart, "_label_xabcd", lambda *args: (make_pivots(VALID_PATTERNS["Gartley"]),))
    monkeypatch.setattr(chart, "_dispatch_retracement_validators", lambda pivots: (match, match))

    assert chart._build_harmonic_candidates(frame, (), ()) == (match,)


def test_build_harmonic_candidate_composes_plural_builder_and_selector(monkeypatch) -> None:
    frame = make_swing_frame(5)
    matches = (make_match(),)
    selected = matches[0]
    calls = []
    monkeypatch.setattr(chart, "_build_harmonic_candidates", lambda *args: calls.append("build") or matches)
    monkeypatch.setattr(chart, "_select_harmonic_match", lambda value: calls.append(("select", value)) or selected)

    assert chart._build_harmonic_candidate(frame, (), ()) is selected
    assert calls == ["build", ("select", matches)]


def make_swing_frame(length: int = 8) -> pd.DataFrame:
    values = np.arange(length, dtype=float)
    return pd.DataFrame(
        {
            "High": 100.0 + values,
            "Low": 90.0 - values,
            "ATR": np.full(length, 2.0),
        }
    )


def test_swing_canonicalizes_valid_numpy_scalars_and_is_frozen() -> None:
    swing = chart._Swing(np.int64(3), np.float64(101.5), "H")

    assert swing == chart._Swing(3, 101.5, "H")
    assert type(swing.position) is int
    assert type(swing.price) is float
    with pytest.raises(FrozenInstanceError):
        swing.price = 0.0


@pytest.mark.parametrize(
    ("position", "price", "kind", "error"),
    (
        (True, 1.0, "H", TypeError),
        (np.bool_(False), 1.0, "L", TypeError),
        (1.5, 1.0, "H", TypeError),
        (-1, 1.0, "H", ValueError),
        (1, True, "H", TypeError),
        (1, np.bool_(False), "L", TypeError),
        (1, "1.0", "H", TypeError),
        (1, np.nan, "H", ValueError),
        (1, np.inf, "L", ValueError),
        (1, 1.0, "X", ValueError),
    ),
)
def test_swing_rejects_invalid_values(position, price, kind, error) -> None:
    with pytest.raises(error):
        chart._Swing(position, price, kind)


def test_swing_huge_real_price_raises_value_error_not_overflow() -> None:
    with pytest.raises(ValueError):
        chart._Swing(0, 10**400, "H")


def test_collect_raw_swings_filters_deduplicates_collisions_and_sorts() -> None:
    frame = make_swing_frame(6)
    frame.loc[1, "High"] = np.nan
    frame.loc[5, "Low"] = np.inf

    swings = chart._collect_raw_swings(
        frame,
        highs_idx=[np.int64(4), 4, 2, -1, 99, True, 1.5, 1],
        lows_idx=[3, 2, 3, np.bool_(False), 5],
        visible_start=0,
    )

    assert swings == (
        chart._Swing(3, 87.0, "L"),
        chart._Swing(4, 104.0, "H"),
    )


def test_collect_raw_swings_filters_window_before_later_consolidation() -> None:
    frame = make_swing_frame(205)

    swings = chart._collect_raw_swings(
        frame,
        highs_idx=[4, 6, 204],
        lows_idx=[3, 5, 203],
        visible_start=5,
    )

    assert tuple(swing.position for swing in swings) == (5, 6, 203, 204)
    assert all(5 <= swing.position < len(frame) for swing in swings)


@pytest.mark.parametrize("visible_start", (True, np.bool_(False), -1, 7, 1.5))
def test_collect_raw_swings_rejects_invalid_visible_start(visible_start) -> None:
    with pytest.raises(ValueError):
        chart._collect_raw_swings(make_swing_frame(6), [], [], visible_start)


def test_collect_raw_swings_returns_empty_when_price_columns_are_missing() -> None:
    assert chart._collect_raw_swings(pd.DataFrame({"Close": [1.0]}), [0], [0], 0) == ()


def test_collect_raw_swings_ignores_huge_price_without_losing_valid_swings() -> None:
    frame = pd.DataFrame(
        {
            "High": pd.Series([100.0, 10**400, 102.0], dtype=object),
            "Low": [90.0, 89.0, 88.0],
        }
    )

    assert chart._collect_raw_swings(frame, [0, 1, 2], [], 0) == (
        chart._Swing(0, 100.0, "H"),
        chart._Swing(2, 102.0, "H"),
    )


def test_collect_raw_swings_accepts_generator_indices() -> None:
    frame = make_swing_frame(4)

    assert chart._collect_raw_swings(frame, (value for value in [3, 1]), [], 0) == (
        chart._Swing(1, 101.0, "H"),
        chart._Swing(3, 103.0, "H"),
    )


def test_collect_raw_swings_accepts_numpy_array_indices() -> None:
    frame = make_swing_frame(4)

    assert chart._collect_raw_swings(frame, np.array([2]), np.array([1]), 0) == (
        chart._Swing(1, 89.0, "L"),
        chart._Swing(2, 102.0, "H"),
    )


def test_collect_raw_swings_handles_empty_dataframe() -> None:
    frame = make_swing_frame(0)

    assert chart._collect_raw_swings(frame, [0], [0], 0) == ()


def test_collect_raw_swings_visible_start_at_end_returns_empty() -> None:
    frame = make_swing_frame(4)

    assert chart._collect_raw_swings(frame, [3], [2], len(frame)) == ()


def test_minimum_swing_move_uses_positive_visible_atr_with_half_factor() -> None:
    frame = pd.DataFrame({"ATR": [100.0, 2.0, 4.0]})

    assert chart._minimum_swing_move(frame, 1) == pytest.approx(1.5)


def test_minimum_swing_move_ignores_invalid_atr_values() -> None:
    frame = pd.DataFrame(
        {"ATR": [np.nan, np.inf, -2.0, 0.0, True, np.bool_(False), 2.0, 4.0]}
    )

    assert chart._minimum_swing_move(frame, 0) == pytest.approx(1.5)


def test_minimum_swing_move_ignores_huge_atr_and_keeps_valid_values() -> None:
    frame = pd.DataFrame(
        {"ATR": pd.Series([10**400, 2.0, 4.0], dtype=object)}
    )

    assert chart._minimum_swing_move(frame, 0) == pytest.approx(1.5)


def test_minimum_swing_move_ignores_strings_and_objects() -> None:
    frame = pd.DataFrame(
        {"ATR": pd.Series(["2.0", object(), 2.0], dtype=object)}
    )

    assert chart._minimum_swing_move(frame, 0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "frame",
    (
        pd.DataFrame({"Close": [1.0]}),
        pd.DataFrame({"ATR": [np.nan, np.inf]}),
        pd.DataFrame({"ATR": [0.0, -1.0]}),
    ),
)
def test_minimum_swing_move_returns_none_without_positive_finite_atr(frame) -> None:
    assert chart._minimum_swing_move(frame, 0) is None


@pytest.mark.parametrize("visible_start", (True, np.bool_(False), -1, 4, 1.5))
def test_minimum_swing_move_rejects_invalid_visible_start(visible_start) -> None:
    with pytest.raises(ValueError):
        chart._minimum_swing_move(pd.DataFrame({"ATR": [1.0, 2.0, 3.0]}), visible_start)


def test_reduce_alternating_swings_consolidates_highs_by_maximum() -> None:
    swings = (
        chart._Swing(0, 10.0, "H"),
        chart._Swing(1, 12.0, "H"),
        chart._Swing(2, 5.0, "L"),
    )

    assert chart._reduce_alternating_swings(swings, None) == (swings[1], swings[2])


def test_reduce_alternating_swings_consolidates_lows_by_minimum() -> None:
    swings = (
        chart._Swing(0, 5.0, "L"),
        chart._Swing(1, 3.0, "L"),
        chart._Swing(2, 10.0, "H"),
    )

    assert chart._reduce_alternating_swings(swings, None) == (swings[1], swings[2])


@pytest.mark.parametrize("kind", ("H", "L"))
def test_reduce_alternating_swings_equal_extreme_keeps_latest(kind: str) -> None:
    swings = (chart._Swing(0, 10.0, kind), chart._Swing(1, 10.0, kind))

    assert chart._reduce_alternating_swings(swings, None) == (swings[1],)


def test_reduce_alternating_swings_atr_removal_reconsolidates_highs() -> None:
    swings = (
        chart._Swing(0, 10.0, "H"),
        chart._Swing(1, 9.5, "L"),
        chart._Swing(2, 12.0, "H"),
        chart._Swing(3, 8.0, "L"),
    )

    assert chart._reduce_alternating_swings(swings, 1.0) == (swings[2], swings[3])


def test_reduce_alternating_swings_atr_removal_reconsolidates_lows() -> None:
    swings = (
        chart._Swing(0, 0.0, "L"),
        chart._Swing(1, 0.5, "H"),
        chart._Swing(2, -2.0, "L"),
        chart._Swing(3, 3.0, "H"),
    )

    assert chart._reduce_alternating_swings(swings, 1.0) == (swings[2], swings[3])


def test_reduce_alternating_swings_repeats_until_fixed_point() -> None:
    swings = (
        chart._Swing(0, 10.0, "H"),
        chart._Swing(1, 9.5, "L"),
        chart._Swing(2, 12.0, "H"),
        chart._Swing(3, 11.5, "L"),
        chart._Swing(4, 15.0, "H"),
        chart._Swing(5, 10.0, "L"),
    )

    assert chart._reduce_alternating_swings(swings, 1.0) == (swings[4], swings[5])


def test_reduce_alternating_swings_accepts_move_equal_to_threshold() -> None:
    swings = (chart._Swing(0, 10.0, "H"), chart._Swing(1, 9.0, "L"))

    assert chart._reduce_alternating_swings(swings, 1.0) == swings


def test_reduce_alternating_swings_none_only_consolidates_types() -> None:
    swings = (
        chart._Swing(0, 10.0, "H"),
        chart._Swing(1, 9.9, "L"),
        chart._Swing(2, 11.0, "H"),
    )

    assert chart._reduce_alternating_swings(swings, None) == swings


def test_reduce_alternating_swings_reduces_to_exact_expected_swing() -> None:
    swings = tuple(
        chart._Swing(position, price, kind)
        for position, price, kind in (
            (0, 10.0, "H"),
            (1, 9.5, "L"),
            (2, 12.0, "H"),
            (3, 11.5, "L"),
            (4, 15.0, "H"),
        )
    )

    assert chart._reduce_alternating_swings(swings, 1.0) == (swings[4],)


@pytest.mark.parametrize("minimum_move", (True, np.bool_(False), -1.0, np.inf, np.nan))
def test_reduce_alternating_swings_rejects_invalid_minimum_move(minimum_move) -> None:
    with pytest.raises(ValueError):
        chart._reduce_alternating_swings((chart._Swing(0, 1.0, "H"),), minimum_move)


def test_reduce_alternating_swings_huge_minimum_move_raises_value_error() -> None:
    with pytest.raises(ValueError):
        chart._reduce_alternating_swings(
            (chart._Swing(0, 1.0, "H"),),
            10**400,
        )


@pytest.mark.parametrize(
    "swings",
    (
        (chart._Swing(1, 1.0, "H"), chart._Swing(0, 0.0, "L")),
        (chart._Swing(0, 1.0, "H"), chart._Swing(0, 0.0, "L")),
        (chart._Swing(0, 1.0, "H"), object()),
    ),
)
def test_reduce_alternating_swings_rejects_invalid_structure(swings) -> None:
    with pytest.raises(ValueError):
        chart._reduce_alternating_swings(swings, None)


def test_reduce_alternating_swings_is_idempotent() -> None:
    swings = (
        chart._Swing(0, 10.0, "H"),
        chart._Swing(1, 9.5, "L"),
        chart._Swing(2, 12.0, "H"),
        chart._Swing(3, 8.0, "L"),
    )
    reduced = chart._reduce_alternating_swings(swings, 1.0)

    assert chart._reduce_alternating_swings(reduced, 1.0) == reduced


def test_reduce_alternating_swings_does_not_mutate_input() -> None:
    swings = (
        chart._Swing(0, 10.0, "H"),
        chart._Swing(1, 9.5, "L"),
        chart._Swing(2, 12.0, "H"),
    )
    snapshot = tuple((swing.position, swing.price, swing.kind) for swing in swings)

    chart._reduce_alternating_swings(swings, 1.0)

    assert tuple((swing.position, swing.price, swing.kind) for swing in swings) == snapshot


def alternating_swings(count: int) -> tuple:
    return tuple(
        chart._Swing(
            position=index * 2,
            price=110.0 + index if index % 2 == 0 else 90.0 - index,
            kind="H" if index % 2 == 0 else "L",
        )
        for index in range(count)
    )


def test_label_xabcd_returns_empty_for_fewer_than_five_swings() -> None:
    assert chart._label_xabcd(alternating_swings(4)) == ()


def test_label_xabcd_creates_one_exact_xabcd_window() -> None:
    swings = alternating_swings(5)

    windows = chart._label_xabcd(swings)

    assert len(windows) == 1
    assert tuple(pivot.label for pivot in windows[0]) == ("X", "A", "B", "C", "D")
    assert tuple(pivot.position for pivot in windows[0]) == (0, 2, 4, 6, 8)
    assert tuple(pivot.price for pivot in windows[0]) == (
        110.0,
        89.0,
        112.0,
        87.0,
        114.0,
    )


def test_label_xabcd_creates_all_consecutive_windows() -> None:
    swings = alternating_swings(6)

    windows = chart._label_xabcd(swings)

    assert tuple(tuple(pivot.position for pivot in window) for window in windows) == (
        (0, 2, 4, 6, 8),
        (2, 4, 6, 8, 10),
    )
    assert all(tuple(pivot.label for pivot in window) == ("X", "A", "B", "C", "D") for window in windows)


@pytest.mark.parametrize(
    "swings",
    (
        (chart._Swing(0, 10.0, "H"), chart._Swing(1, 9.0, "H")),
        (chart._Swing(1, 10.0, "H"), chart._Swing(0, 9.0, "L")),
        (chart._Swing(0, 10.0, "H"), object()),
    ),
)
def test_label_xabcd_rejects_invalid_sequence(swings) -> None:
    with pytest.raises(ValueError):
        chart._label_xabcd(swings)


def test_label_xabcd_does_not_validate_score_or_mutate_input(monkeypatch) -> None:
    def unexpected_call(*_args, **_kwargs):
        raise AssertionError("labeling must not validate or score patterns")

    monkeypatch.setattr(chart, "_dispatch_retracement_validators", unexpected_call)
    monkeypatch.setattr(chart, "_validate_retracement_pattern", unexpected_call)
    monkeypatch.setattr(chart, "_weighted_score", unexpected_call)
    swings = alternating_swings(5)
    snapshot = tuple((swing.position, swing.price, swing.kind) for swing in swings)

    assert len(chart._label_xabcd(swings)) == 1
    assert tuple((swing.position, swing.price, swing.kind) for swing in swings) == snapshot


def make_chart_frame() -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=40, freq="1h")
    close = np.linspace(100.0, 110.0, len(index))
    return pd.DataFrame(
        {
            "Open": close - 0.2,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.full(len(index), 1_000.0),
            "EMA_200": close,
            "SMA_20": close,
            "ATR": np.full(len(index), 2.0),
            "RSI": np.full(len(index), 50.0),
            "BullishOB": False,
            "BearishOB": False,
        },
        index=index,
    )


def test_build_chart_rejects_empty_dataframe_with_explicit_error() -> None:
    empty = make_chart_frame().iloc[:0]

    with pytest.raises(ValueError, match="^df must contain at least one row$"):
        chart.build_chart(
            empty, {}, 98.0, 112.0, 114.0, 116.0, "COMPRA", "TESTE", None, None
        )


def test_build_chart_rejects_empty_dataframe_before_builder_or_plotly(
    monkeypatch,
) -> None:
    empty = make_chart_frame().iloc[:0]

    def unexpected_call(*args, **kwargs):
        pytest.fail("empty DataFrame must be rejected before harmonic or Plotly work")

    monkeypatch.setattr(chart, "_build_harmonic_candidate", unexpected_call)
    monkeypatch.setattr(chart, "make_subplots", unexpected_call)

    with pytest.raises(ValueError, match="^df must contain at least one row$"):
        chart.build_chart(
            empty,
            {},
            98.0,
            112.0,
            114.0,
            116.0,
            "COMPRA",
            "TESTE",
            np.array([]),
            np.array([]),
        )


def test_build_chart_single_row_and_missing_swing_indices_remain_supported() -> None:
    figure = chart.build_chart(
        make_chart_frame().iloc[:1],
        {},
        98.0,
        112.0,
        114.0,
        116.0,
        "COMPRA",
        "TESTE",
        None,
        None,
    )

    assert isinstance(figure, chart.go.Figure)


def test_harmonic_requires_valid_internal_b_and_c_ratios() -> None:
    assert chart._dispatch_retracement_validators(make_pivots((0.0,100.0,99.0,98.0,21.4))) == ()


def test_chart_annotates_all_four_harmonic_legs(monkeypatch) -> None:
    frame = make_chart_frame()
    match=full_ratio_match(positions=(10,15,20,25,30))
    calls=[]
    monkeypatch.setattr(chart, "_build_harmonic_candidate", lambda *args: calls.append(args) or match)

    figure = chart.build_chart(
        frame,
        stats={},
        sl=98.0,
        tp1=112.0,
        tp2=114.0,
        tp3=116.0,
        direcao="COMPRA",
        ativo_label="TESTE",
        highs_idx=np.array([15, 25]),
        lows_idx=np.array([10, 20, 30]),
    )

    legs=[a for a in figure.layout.annotations if a.name=="harmonic-leg"]
    traces=[t for t in figure.data if t.meta and t.meta.get("role")=="harmonic-xabcd"]
    assert len(calls)==1 and len(legs)==4 and len(traces)==1
    payload=figure.to_json()
    assert not any(token in payload for token in ("NaN","Infinity","-Infinity"))


def test_chart_none_match_draws_no_harmonic(monkeypatch) -> None:
    frame=make_chart_frame(); monkeypatch.setattr(chart,"_build_harmonic_candidate",lambda *args: None)
    figure=chart.build_chart(frame,{},98,112,114,116,"COMPRA","TESTE",np.array([]),np.array([]))
    assert not [t for t in figure.data if t.meta and t.meta.get("role")=="harmonic-xabcd"]


def test_chart_preserves_signature_and_resolves_tail_offset(monkeypatch) -> None:
    frame=pd.concat([make_chart_frame()]*6,ignore_index=True)
    frame.index=pd.date_range("2026-01-01",periods=len(frame),freq="h")
    match=full_ratio_match(positions=(210,215,220,225,230))
    monkeypatch.setattr(chart,"_build_harmonic_candidate",lambda *args: match)
    figure=chart.build_chart(frame,{},98,112,114,116,"COMPRA","TESTE",np.array([]),np.array([]))
    trace=next(t for t in figure.data if t.meta and t.meta.get("role")=="harmonic-xabcd")
    assert tuple(trace.x)==tuple(frame.index[[210,215,220,225,230]])
    assert tuple(inspect.signature(chart.build_chart).parameters)==("df","stats","sl","tp1","tp2","tp3","direcao","ativo_label","highs_idx","lows_idx")


def test_build_chart_accepts_neutral_without_directional_levels() -> None:
    figure = chart.build_chart(
        make_chart_frame(), {}, None, None, None, None, "NEUTRO", "TESTE", None, None
    )

    assert isinstance(figure, chart.go.Figure)


def test_build_chart_rejects_unknown_direction_before_harmonic_builder(monkeypatch) -> None:
    def unexpected_call(*_args, **_kwargs):
        pytest.fail("invalid direction must be rejected before harmonic building")

    monkeypatch.setattr(chart, "_build_harmonic_candidate", unexpected_call)

    with pytest.raises(
        ValueError,
        match="^direcao must be COMPRA, VENDA, or NEUTRO$",
    ):
        chart.build_chart(
            make_chart_frame(), {}, 98.0, 112.0, 114.0, 116.0,
            "LATERAL", "TESTE", np.array([]), np.array([]),
        )


@pytest.mark.parametrize("level_index", range(4))
def test_build_chart_rejects_any_level_for_neutral_direction(level_index: int) -> None:
    levels = [None, None, None, None]
    levels[level_index] = 100.0

    with pytest.raises(
        ValueError,
        match="^neutral direction requires SL and TP levels to be None$",
    ):
        chart.build_chart(
            make_chart_frame(), {}, *levels, "NEUTRO", "TESTE", None, None
        )


@pytest.mark.parametrize("direcao", ("COMPRA", "VENDA"))
@pytest.mark.parametrize(
    "invalid_level",
    (None, True, np.bool_(False), "100", float("nan"), float("inf"), 10**400),
)
def test_directional_chart_rejects_invalid_sl_or_tp_levels(
    direcao: str, invalid_level,
) -> None:
    levels = [98.0, 112.0, 114.0, 116.0]
    levels[2] = invalid_level

    with pytest.raises(
        ValueError,
        match="^directional charts require finite SL and TP levels$",
    ):
        chart.build_chart(
            make_chart_frame(), {}, *levels, direcao, "TESTE", None, None
        )


def test_neutral_chart_omits_directional_elements_and_preserves_core_traces() -> None:
    figure = chart.build_chart(
        make_chart_frame(), {}, None, None, None, None, "NEUTRO", "TESTE", None, None
    )

    annotation_text = tuple(annotation.text or "" for annotation in figure.layout.annotations)
    assert not any(
        token in text
        for text in annotation_text
        for token in ("▲ COMPRA", "▼ VENDA", "SL:", "TP1:", "TP2:", "TP3:")
    )
    assert {trace.name for trace in figure.data} >= {
        "Preço", "EMA 200", "SMA 20", "RSI", "Volume",
    }
    assert {
        (shape.y0, shape.y1) for shape in figure.layout.shapes
    } == {(70, 70), (30, 30), (70, 100), (0, 30)}

    payload = figure.to_json()
    json.loads(payload)
    assert not any(token in payload for token in ("NaN", "Infinity", "-Infinity"))


def test_neutral_chart_preserves_valid_harmonic(monkeypatch) -> None:
    match = full_ratio_match(positions=(10, 15, 20, 25, 30))
    monkeypatch.setattr(chart, "_build_harmonic_candidate", lambda *_args: match)

    figure = chart.build_chart(
        make_chart_frame(), {}, None, None, None, None, "NEUTRO", "TESTE",
        np.array([15, 25]), np.array([10, 20, 30]),
    )

    harmonic_traces = [
        trace for trace in figure.data
        if trace.meta and trace.meta.get("role") == "harmonic-xabcd"
    ]
    assert len(harmonic_traces) == 1


@pytest.mark.parametrize(
    ("direcao", "arrow_text", "arrow_color"),
    (("COMPRA", "▲ COMPRA", "#26a69a"), ("VENDA", "▼ VENDA", "#ef5350")),
)
def test_directional_chart_preserves_levels_arrow_text_colors_and_values(
    direcao: str, arrow_text: str, arrow_color: str,
) -> None:
    levels = (98.0, 112.0, 114.0, 116.0)
    figure = chart.build_chart(
        make_chart_frame(), {}, *levels, direcao, "TESTE", None, None
    )

    annotations = tuple(figure.layout.annotations)
    assert any(annotation.text == arrow_text for annotation in annotations)
    arrow = next(annotation for annotation in annotations if annotation.text == arrow_text)
    assert arrow.arrowcolor == arrow_color
    assert arrow.font.color == arrow_color

    level_annotations = {
        annotation.text for annotation in annotations
        if annotation.text and annotation.text.startswith(("SL:", "TP1:", "TP2:", "TP3:"))
    }
    assert level_annotations == {
        "SL: 98.0000", "TP1: 112.0000", "TP2: 114.0000", "TP3: 116.0000",
    }
    directional_shapes = [
        shape for shape in figure.layout.shapes
        if shape.y0 == shape.y1 and shape.y0 in levels
    ]
    assert tuple(shape.y0 for shape in directional_shapes) == levels
    assert tuple(shape.line.color for shape in directional_shapes) == (
        "#ef5350", "#26a69a", "#26a69a", "#26a69a",
    )
