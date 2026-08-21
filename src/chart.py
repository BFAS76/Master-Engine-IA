from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


_MIN_LEG_LENGTH = 1e-10
_XABCD_LABELS = ("X", "A", "B", "C", "D")


def _finite_real_to_float(value) -> float | None:
    """Convert a non-boolean real to a finite float without leaking errors."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    try:
        numeric_value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric_value if np.isfinite(numeric_value) else None


@dataclass(frozen=True)
class _Pivot:
    position: int
    price: float
    label: str


@dataclass(frozen=True)
class _Swing:
    position: int
    price: float
    kind: str

    def __post_init__(self) -> None:
        if isinstance(self.position, (bool, np.bool_)) or not isinstance(
            self.position, (int, np.integer)
        ):
            raise TypeError("swing position must be an integer")
        if self.position < 0:
            raise ValueError("swing position must be non-negative")
        if isinstance(self.price, (bool, np.bool_)) or not isinstance(self.price, Real):
            raise TypeError("swing price must be a real number")
        numeric_price = _finite_real_to_float(self.price)
        if numeric_price is None:
            raise ValueError("swing price must be finite")
        if self.kind not in ("H", "L"):
            raise ValueError("swing kind must be 'H' or 'L'")

        object.__setattr__(self, "position", int(self.position))
        object.__setattr__(self, "price", numeric_price)


@dataclass(frozen=True)
class _HarmonicMatch:
    name: str
    family: str
    pivots: tuple[_Pivot, ...]
    ratios: tuple[tuple[str, float], ...]
    score: float

    def __post_init__(self) -> None:
        """Copy and canonicalize ratios so the frozen object is deeply immutable."""
        raw_ratios = self.ratios
        if isinstance(raw_ratios, Mapping):
            items = list(raw_ratios.items())
        else:
            if isinstance(raw_ratios, (str, bytes)):
                raise TypeError("ratios must be a mapping or a sequence of pairs")
            try:
                items = list(raw_ratios)
            except TypeError as exc:
                raise TypeError("ratios must be a mapping or a sequence of pairs") from exc

        canonical: list[tuple[str, float]] = []
        seen: set[str] = set()
        for pair in items:
            if isinstance(pair, (str, bytes)):
                raise TypeError("each ratio must be a key-value pair")
            try:
                key, value = pair
            except (TypeError, ValueError) as exc:
                raise TypeError("each ratio must be a key-value pair") from exc
            if not isinstance(key, str):
                raise TypeError("ratio keys must be strings")
            if key in seen:
                raise ValueError(f"duplicate ratio key: {key}")
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError("ratio values must be real numbers")
            numeric_value = float(value)
            if not np.isfinite(numeric_value):
                raise ValueError("ratio values must be finite")
            seen.add(key)
            canonical.append((key, numeric_value))

        object.__setattr__(self, "ratios", tuple(canonical))


# Project policy for exact anchors without a published universal tolerance.
# These values are implementation choices, not classical harmonic tolerances.
_PROJECT_ANCHOR_TOLERANCES = {
    "gartley_ad_xa": 0.020,
    "bat_ad_xa": 0.020,
    "crab_ad_xa": 0.030,
}


# Gartley, Bat and Crab share alternating XABCD geometry and an AD/XA endpoint.
# Published intervals are mandatory and receive no additional tolerance.
_RETRACEMENT_SPECS = {
    "Gartley": {
        "ranges": {
            "ab_xa": (0.618 * 0.97, 0.618 * 1.03),
            "bc_ab": (0.382, 0.886),
            "cd_bc": (1.130, 1.618),
        },
        "endpoint": (0.786, _PROJECT_ANCHOR_TOLERANCES["gartley_ad_xa"]),
        "position": "retracement",
        "score_components": {
            "ab_xa": ((0.618,), (0.618 * 0.97, 0.618 * 1.03)),
            "bc_ab": ((0.382, 0.500, 0.618, 0.786, 0.886), (0.382, 0.886)),
            "cd_bc": ((1.270, 1.618), (1.130, 1.618)),
            "ad_xa": (
                (0.786,),
                (
                    0.786 - _PROJECT_ANCHOR_TOLERANCES["gartley_ad_xa"],
                    0.786 + _PROJECT_ANCHOR_TOLERANCES["gartley_ad_xa"],
                ),
            ),
        },
    },
    "Bat": {
        "ranges": {
            "ab_xa": (0.382, 0.500),
            "bc_ab": (0.382, 0.886),
            "cd_bc": (1.618, 2.618),
        },
        "endpoint": (0.886, _PROJECT_ANCHOR_TOLERANCES["bat_ad_xa"]),
        "position": "retracement",
        "score_components": {
            "ab_xa": ((0.500,), (0.382, 0.500)),
            "bc_ab": ((0.382, 0.500, 0.618, 0.786, 0.886), (0.382, 0.886)),
            "cd_bc": ((1.618, 2.000, 2.618), (1.618, 2.618)),
            "ad_xa": (
                (0.886,),
                (
                    0.886 - _PROJECT_ANCHOR_TOLERANCES["bat_ad_xa"],
                    0.886 + _PROJECT_ANCHOR_TOLERANCES["bat_ad_xa"],
                ),
            ),
        },
    },
    "Crab": {
        "ranges": {
            "ab_xa": (0.382, 0.618),
            "bc_ab": (0.382, 0.886),
            # Project decision: accept the complete continuous interval.
            "cd_bc": (2.240, 3.618),
        },
        "endpoint": (1.618, _PROJECT_ANCHOR_TOLERANCES["crab_ad_xa"]),
        "position": "extension",
        "score_components": {
            "ab_xa": ((0.382, 0.500, 0.618), (0.382, 0.618)),
            "bc_ab": ((0.382, 0.500, 0.618, 0.786, 0.886), (0.382, 0.886)),
            # Preferred projections affect score only, never mandatory acceptance.
            "cd_bc": ((2.618, 3.140, 3.618), (2.240, 3.618)),
            "ad_xa": (
                (1.618,),
                (
                    1.618 - _PROJECT_ANCHOR_TOLERANCES["crab_ad_xa"],
                    1.618 + _PROJECT_ANCHOR_TOLERANCES["crab_ad_xa"],
                ),
            ),
        },
    },
}

_RETRACEMENT_PATTERN_ORDER = (
    "Gartley",
    "Bat",
    "Crab",
)

_PATTERN_PRIORITY = {
    "Gartley": 0,
    "Bat": 1,
    "Crab": 2,
}


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    """Return a finite absolute ratio or None for an invalid reference leg."""
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return None
    if abs(denominator) <= _MIN_LEG_LENGTH:
        return None
    ratio = abs(numerator) / abs(denominator)
    return float(ratio) if np.isfinite(ratio) else None


def _validate_pivots(pivots, expected_labels: tuple[str, ...]) -> bool:
    """Validate labels, strict time order, finite prices and leg alternation."""
    if len(pivots) != 5 or tuple(expected_labels) != _XABCD_LABELS:
        return False
    if tuple(pivot.label for pivot in pivots) != _XABCD_LABELS:
        return False

    positions = tuple(pivot.position for pivot in pivots)
    if any(isinstance(position, (bool, np.bool_)) for position in positions):
        return False
    if any(not isinstance(position, (int, np.integer)) for position in positions):
        return False
    if any(left >= right for left, right in zip(positions, positions[1:])):
        return False

    prices = np.asarray([pivot.price for pivot in pivots], dtype=float)
    if not np.isfinite(prices).all():
        return False
    legs = np.diff(prices)
    if np.any(np.abs(legs) <= _MIN_LEG_LENGTH):
        return False
    return bool(np.all(legs[:-1] * legs[1:] < 0))


def _in_range(value: float, lower: float, upper: float) -> bool:
    """Test a finite value against an inclusive finite interval."""
    if not all(np.isfinite(item) for item in (value, lower, upper)):
        return False
    return bool(lower <= upper and lower <= value <= upper)


def _near_anchor(value: float, anchor: float, tolerance: float) -> bool:
    """Test an exact anchor using one explicit, strictly positive tolerance."""
    if not all(np.isfinite(item) for item in (value, anchor, tolerance)):
        return False
    if tolerance <= 0:
        return False
    return _in_range(value, anchor - tolerance, anchor + tolerance)


def _anchor_normalizer(
    anchors: tuple[float, ...], bounds: tuple[float, float]
) -> float | None:
    """Calculate max(min distance to an anchor) over a closed interval."""
    if not anchors or len(bounds) != 2:
        return None
    lower, upper = bounds
    if not all(np.isfinite(item) for item in (*anchors, lower, upper)):
        return None
    if lower >= upper or any(not _in_range(anchor, lower, upper) for anchor in anchors):
        return None

    ordered = tuple(sorted(set(float(anchor) for anchor in anchors)))
    candidates = [lower, upper]
    candidates.extend(
        (left + right) / 2.0 for left, right in zip(ordered, ordered[1:])
    )
    normalizer = max(
        min(abs(candidate - anchor) for anchor in ordered) for candidate in candidates
    )
    return float(normalizer) if np.isfinite(normalizer) and normalizer > 0 else None


def _clamped_penalty(
    value: float,
    anchors: tuple[float, ...],
    bounds: tuple[float, float],
) -> float | None:
    """Normalize distance to the closest anchor and clamp it to [0, 1]."""
    if not np.isfinite(value):
        return None
    normalizer = _anchor_normalizer(anchors, bounds)
    if normalizer is None:
        return None
    raw_penalty = min(abs(value - anchor) for anchor in anchors) / normalizer
    if not np.isfinite(raw_penalty):
        return None
    return float(np.clip(raw_penalty, 0.0, 1.0))


def _weighted_score(components) -> float | None:
    """Combine fixed weighted penalties; a missing component scores worst."""
    if not components:
        return None
    weighted_total = 0.0
    total_weight = 0.0
    for penalty, weight in components:
        if not np.isfinite(weight) or weight <= 0:
            return None
        if penalty is None:
            bounded_penalty = 1.0
        elif not np.isfinite(penalty):
            return None
        else:
            bounded_penalty = float(np.clip(penalty, 0.0, 1.0))
        weighted_total += bounded_penalty * weight
        total_weight += weight
    if not np.isfinite(weighted_total) or not np.isfinite(total_weight) or total_weight <= 0:
        return None
    return float(np.clip(weighted_total / total_weight, 0.0, 1.0))


def _validate_retracement_pattern(
    pivots, pattern_name: str
) -> _HarmonicMatch | None:
    """Validate Gartley, Bat or Crab with their common AD/XA geometry."""
    spec = _RETRACEMENT_SPECS.get(pattern_name)
    if spec is None or not _validate_pivots(pivots, _XABCD_LABELS):
        return None

    x, a, b, c, d = (float(pivot.price) for pivot in pivots)
    xa, ab, bc, cd = (abs(value) for value in np.diff((x, a, b, c, d)))
    calculated = (
        ("ab_xa", _safe_ratio(ab, xa)),
        ("bc_ab", _safe_ratio(bc, ab)),
        ("cd_bc", _safe_ratio(cd, bc)),
        ("ad_xa", _safe_ratio(d - a, a - x)),
    )
    if any(value is None for _, value in calculated):
        return None
    ratios = tuple((name, float(value)) for name, value in calculated)
    ratio_map = dict(ratios)

    if not all(
        _in_range(ratio_map[name], lower, upper)
        for name, (lower, upper) in spec["ranges"].items()
    ):
        return None
    endpoint, tolerance = spec["endpoint"]
    if not _near_anchor(ratio_map["ad_xa"], endpoint, tolerance):
        return None

    direction = 1.0 if a > x else -1.0
    nx, na, nb, nc, nd = tuple(
        (price - x) * direction for price in (x, a, b, c, d)
    )
    if spec["position"] == "retracement":
        position_valid = nx < nd < nb < na and nb < nc < na
    else:
        position_valid = nd < nx < nb < na and nb < nc < na
    if not position_valid:
        return None

    components = tuple(
        (
            _clamped_penalty(ratio_map[name], anchors, bounds),
            1.0,
        )
        for name, (anchors, bounds) in spec["score_components"].items()
    )
    score = _weighted_score(components)
    if score is None or not _in_range(score, 0.0, 1.0):
        return None

    return _HarmonicMatch(
        name=pattern_name,
        family="xabcd",
        pivots=tuple(pivots),
        ratios=ratios,
        score=score,
    )


def _dispatch_retracement_validators(
    pivots: tuple[_Pivot, ...],
) -> tuple[_HarmonicMatch, ...]:
    """Run the retracement validators in their fixed project order."""
    matches = []
    for pattern_name in _RETRACEMENT_PATTERN_ORDER:
        match = _validate_retracement_pattern(pivots, pattern_name)
        if match is not None:
            matches.append(match)
    return tuple(matches)


def _is_selectable_harmonic_match(match) -> bool:
    """Return whether a match satisfies the defensive XABCD contract."""
    if not isinstance(match, _HarmonicMatch):
        return False
    if match.name not in _PATTERN_PRIORITY or match.family != "xabcd":
        return False
    if not isinstance(match.pivots, tuple) or len(match.pivots) != 5:
        return False
    if any(not isinstance(pivot, _Pivot) for pivot in match.pivots):
        return False
    labels = tuple(pivot.label for pivot in match.pivots)
    if any(not isinstance(label, str) for label in labels) or labels != _XABCD_LABELS:
        return False
    positions = []
    for pivot in match.pivots:
        if isinstance(pivot.position, (bool, np.bool_)) or not isinstance(
            pivot.position, (int, np.integer)
        ):
            return False
        try:
            position = int(pivot.position)
        except (TypeError, ValueError, OverflowError):
            return False
        if position < 0 or _finite_real_to_float(pivot.price) is None:
            return False
        positions.append(position)
    if any(left >= right for left, right in zip(positions, positions[1:])):
        return False
    # Exotic Real implementations may still fail NumPy conversion inside the
    # unchanged Checkpoint 1 validator after passing the checks above.
    try:
        pivots_valid = _validate_pivots(match.pivots, _XABCD_LABELS)
    except (TypeError, ValueError, OverflowError, AttributeError):
        return False
    if not pivots_valid:
        return False
    if not isinstance(match.ratios, tuple):
        return False
    ratio_keys = set()
    for ratio in match.ratios:
        if not isinstance(ratio, tuple) or len(ratio) != 2:
            return False
        key, value = ratio
        if (
            not isinstance(key, str)
            or key in ratio_keys
            or not isinstance(value, float)
            or not np.isfinite(value)
        ):
            return False
        ratio_keys.add(key)
    score = _finite_real_to_float(match.score)
    return score is not None and 0.0 <= score <= 1.0


def _deduplicate_harmonic_matches(
    matches: tuple[_HarmonicMatch, ...],
) -> tuple[_HarmonicMatch, ...]:
    """Keep the best deterministic representation for every match key."""
    unique = {}
    for match in matches:
        if not _is_selectable_harmonic_match(match):
            continue
        positions = tuple(pivot.position for pivot in match.pivots)
        key = (positions, match.name, match.family)
        current = unique.get(key)
        if current is None or (match.score, match.ratios) < (
            current.score,
            current.ratios,
        ):
            unique[key] = match
    return tuple(unique[key] for key in sorted(unique))


def _select_harmonic_match(
    matches: tuple[_HarmonicMatch, ...],
) -> _HarmonicMatch | None:
    """Select by completion recency, then quality and deterministic ties."""
    valid = tuple(match for match in matches if _is_selectable_harmonic_match(match))
    if not valid:
        return None
    return min(
        valid,
        key=lambda match: (
            -match.pivots[-1].position,
            float(match.score),
            _PATTERN_PRIORITY[match.name],
            tuple(pivot.position for pivot in match.pivots),
            match.name,
            match.ratios,
        ),
    )


def _harmonic_ratio_map(harmonic_match: _HarmonicMatch) -> dict[str, float] | None:
    """Return a copied semantic ratio map; finite extra ratios are preserved."""
    if not _is_selectable_harmonic_match(harmonic_match):
        return None
    result = {}
    for key, value in harmonic_match.ratios:
        if key in result:
            return None
        numeric = _finite_real_to_float(value)
        if numeric is None:
            return None
        result[key] = numeric
    required = {"ab_xa", "bc_ab", "cd_bc", "ad_xa"}
    return result if required <= result.keys() else None


def _add_harmonic_to_chart(fig, harmonic_match, df_visible, tail_offset) -> None:
    """Add a harmonic match after pre-validating all inputs.

    Invalid inputs cannot mutate the figure. Plotly failures after ``add_trace``
    are propagated and do not have transactional rollback guarantees.
    """
    if not isinstance(fig, go.Figure) or not isinstance(df_visible, pd.DataFrame):
        return
    if len(df_visible) == 0 or isinstance(tail_offset, (bool, np.bool_)) or not isinstance(tail_offset, (int, np.integer)):
        return
    tail_offset = int(tail_offset)
    if tail_offset < 0 or not _is_selectable_harmonic_match(harmonic_match):
        return
    ratios = _harmonic_ratio_map(harmonic_match)
    if ratios is None:
        return
    local = tuple(p.position - tail_offset for p in harmonic_match.pivots)
    if any(not 0 <= pos < len(df_visible) for pos in local) or any(a >= b for a, b in zip(local, local[1:])):
        return
    timestamps = tuple(df_visible.index[pos] for pos in local)
    prices = tuple(_finite_real_to_float(p.price) for p in harmonic_match.pivots)
    score = _finite_real_to_float(harmonic_match.score)
    if any(price is None for price in prices) or score is None:
        return
    try:
        midpoints = tuple(timestamps[i] + (timestamps[i + 1] - timestamps[i]) / 2 for i in range(4))
    except (TypeError, ValueError, OverflowError):
        return
    color = "green" if prices[1] > prices[0] else "red"
    leg_texts = ("XA 1.000", f"AB/XA {ratios['ab_xa']:.3f}", f"BC/AB {ratios['bc_ab']:.3f}", f"CD/BC {ratios['cd_bc']:.3f}")
    quality = float(np.clip(100.0 * (1.0 - score), 0.0, 100.0))
    summary = f"{harmonic_match.name} — qualidade estrutural {quality:.1f}%".replace(f"{quality:.1f}", f"{quality:.1f}".replace(".", ","))

    fig.add_trace(go.Scatter(x=timestamps, y=prices, mode="lines+markers", name=harmonic_match.name,
        line=dict(color=color), marker=dict(color=color), customdata=_XABCD_LABELS,
        hovertemplate="%{customdata}: %{y}<extra></extra>", meta={"role":"harmonic-xabcd","pattern":harmonic_match.name,"family":harmonic_match.family}))
    for i, text in enumerate(leg_texts):
        fig.add_annotation(x=midpoints[i], y=(prices[i] + prices[i+1]) / 2, text=text,
            name="harmonic-leg", showarrow=False, font=dict(color=color))
    fig.add_annotation(x=timestamps[-1], y=prices[-1], text=summary, name="harmonic-summary",
        showarrow=True, font=dict(color=color), arrowcolor=color)


def _validate_visible_start(df: pd.DataFrame, visible_start: int) -> int:
    if isinstance(visible_start, (bool, np.bool_)) or not isinstance(
        visible_start, (int, np.integer)
    ):
        raise ValueError("visible_start must be an integer within the DataFrame")
    canonical = int(visible_start)
    if not 0 <= canonical <= len(df):
        raise ValueError("visible_start must be an integer within the DataFrame")
    return canonical


def _collect_raw_swings(
    df: pd.DataFrame,
    highs_idx,
    lows_idx,
    visible_start: int,
) -> tuple[_Swing, ...]:
    """Collect finite, visible high/low swings without consolidating them."""
    visible_start = _validate_visible_start(df, visible_start)
    if "High" not in df.columns or "Low" not in df.columns:
        return ()

    def valid_positions(values) -> set[int]:
        try:
            iterator = iter(values)
        except TypeError:
            return set()
        positions = set()
        for value in iterator:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                continue
            position = int(value)
            if visible_start <= position < len(df):
                positions.add(position)
        return positions

    high_positions = valid_positions(highs_idx)
    low_positions = valid_positions(lows_idx)
    collisions = high_positions & low_positions
    high_positions -= collisions
    low_positions -= collisions

    swings = []
    for kind, column, positions in (
        ("H", "High", high_positions),
        ("L", "Low", low_positions),
    ):
        for position in positions:
            price = df[column].iloc[position]
            numeric_price = _finite_real_to_float(price)
            if numeric_price is not None:
                swings.append(_Swing(position, numeric_price, kind))

    return tuple(sorted(swings, key=lambda swing: swing.position))


def _minimum_swing_move(
    df: pd.DataFrame,
    visible_start: int,
) -> float | None:
    """Return half the mean positive finite ATR in the visible window."""
    visible_start = _validate_visible_start(df, visible_start)
    if "ATR" not in df.columns:
        return None

    valid_atr = []
    for value in df["ATR"].iloc[visible_start:]:
        numeric_value = _finite_real_to_float(value)
        if numeric_value is not None and numeric_value > 0.0:
            valid_atr.append(numeric_value)
    if not valid_atr:
        return None

    with np.errstate(over="ignore", invalid="ignore"):
        minimum_move = float(np.mean(valid_atr)) * 0.5
    return minimum_move if np.isfinite(minimum_move) and minimum_move > 0.0 else None


def _reduce_alternating_swings(
    swings: tuple[_Swing, ...],
    minimum_move: float | None,
) -> tuple[_Swing, ...]:
    """Consolidate swing types and remove sub-threshold moves to a fixed point."""
    try:
        current = tuple(swings)
    except TypeError as exc:
        raise ValueError("swings must be an ordered sequence") from exc
    if any(not isinstance(swing, _Swing) for swing in current):
        raise ValueError("every element must be a Swing")
    if any(
        left.position >= right.position for left, right in zip(current, current[1:])
    ):
        raise ValueError("swing positions must be unique and strictly increasing")

    if minimum_move is not None:
        minimum_move = _finite_real_to_float(minimum_move)
        if minimum_move is None or minimum_move < 0.0:
            raise ValueError("minimum_move must be a finite non-negative number")

    def consolidate(sequence: tuple[_Swing, ...]) -> tuple[_Swing, ...]:
        result = []
        for swing in sequence:
            if not result or result[-1].kind != swing.kind:
                result.append(swing)
                continue
            previous = result[-1]
            more_extreme = (
                swing.price >= previous.price
                if swing.kind == "H"
                else swing.price <= previous.price
            )
            if more_extreme:
                result[-1] = swing
        return tuple(result)

    current = consolidate(current)
    if minimum_move is None:
        return current

    while True:
        rejected_index = next(
            (
                index
                for index in range(1, len(current))
                if abs(current[index].price - current[index - 1].price) < minimum_move
            ),
            None,
        )
        if rejected_index is None:
            return current
        current = consolidate(
            current[:rejected_index] + current[rejected_index + 1 :]
        )


def _label_xabcd(
    swings: tuple[_Swing, ...],
) -> tuple[tuple[_Pivot, ...], ...]:
    """Convert every consecutive five-swing window into labeled XABCD pivots."""
    try:
        sequence = tuple(swings)
    except TypeError as exc:
        raise ValueError("swings must be an ordered alternating sequence") from exc
    if any(not isinstance(swing, _Swing) for swing in sequence):
        raise ValueError("every element must be a Swing")
    if any(
        left.position >= right.position for left, right in zip(sequence, sequence[1:])
    ):
        raise ValueError("swing positions must be unique and strictly increasing")
    if any(left.kind == right.kind for left, right in zip(sequence, sequence[1:])):
        raise ValueError("swing types must alternate")
    if len(sequence) < 5:
        return ()

    return tuple(
        tuple(
            _Pivot(swing.position, swing.price, label)
            for swing, label in zip(sequence[start : start + 5], _XABCD_LABELS)
        )
        for start in range(len(sequence) - 4)
    )


def _build_harmonic_candidates(
    df: pd.DataFrame,
    highs_idx,
    lows_idx,
) -> tuple[_HarmonicMatch, ...]:
    """Build all valid retracement-pattern candidates in the visible window."""
    visible_start = max(0, len(df) - 200)
    raw_swings = _collect_raw_swings(df, highs_idx, lows_idx, visible_start)
    minimum_move = _minimum_swing_move(df, visible_start)
    swings = _reduce_alternating_swings(raw_swings, minimum_move)
    windows = _label_xabcd(swings)
    matches = tuple(
        match
        for pivots in windows
        for match in _dispatch_retracement_validators(pivots)
    )
    return _deduplicate_harmonic_matches(matches)


def _build_harmonic_candidate(
    df: pd.DataFrame,
    highs_idx,
    lows_idx,
) -> _HarmonicMatch | None:
    """Build candidates once and select the preferred match."""
    return _select_harmonic_match(
        _build_harmonic_candidates(df, highs_idx, lows_idx)
    )


def build_chart(
    df: pd.DataFrame,
    stats: dict,
    sl: float | None,
    tp1: float | None,
    tp2: float | None,
    tp3: float | None,
    direcao: str,
    ativo_label: str,
    highs_idx: np.ndarray | None = None,
    lows_idx: np.ndarray | None = None,
) -> go.Figure:
    """Candlestick chart with all analysis overlays."""

    if len(df) == 0:
        raise ValueError("df must contain at least one row")

    if direcao not in {"COMPRA", "VENDA", "NEUTRO"}:
        raise ValueError("direcao must be COMPRA, VENDA, or NEUTRO")

    levels = (sl, tp1, tp2, tp3)
    if direcao == "NEUTRO":
        if any(level is not None for level in levels):
            raise ValueError("neutral direction requires SL and TP levels to be None")
        directional_levels = None
    else:
        directional_levels = tuple(_finite_real_to_float(level) for level in levels)
        if any(level is None for level in directional_levels):
            raise ValueError("directional charts require finite SL and TP levels")

    harmonic_match = None
    if highs_idx is not None and lows_idx is not None:
        harmonic_match = _build_harmonic_candidate(df, highs_idx, lows_idx)

    # Use last 200 candles max for readability
    n_full = len(df)
    df = df.tail(200).copy()
    tail_offset = n_full - len(df)  # absolute pos = tail_offset + tail_pos
    idx = df.index

    def abs_to_idx(pos: int):
        """Convert absolute df position to DatetimeIndex timestamp."""
        tail_pos = pos - tail_offset
        if 0 <= tail_pos < len(idx):
            return idx[tail_pos]
        return None

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.60, 0.20, 0.20],
        vertical_spacing=0.02,
        subplot_titles=(f"{ativo_label} — Análise Técnica BFAS76", "RSI (14)", "Volume"),
    )

    # --- CANDLESTICKS ---
    fig.add_trace(go.Candlestick(
        x=idx,
        open=df["Open"], high=df["High"],
        low=df["Low"],  close=df["Close"],
        name="Preço",
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
        increasing_fillcolor="#26a69a",
        decreasing_fillcolor="#ef5350",
    ), row=1, col=1)

    # --- EMA 200 ---
    fig.add_trace(go.Scatter(
        x=idx, y=df["EMA_200"],
        name="EMA 200",
        line=dict(color="#f7c948", width=1.5),
    ), row=1, col=1)

    # --- SMA 20 ---
    fig.add_trace(go.Scatter(
        x=idx, y=df["SMA_20"],
        name="SMA 20",
        line=dict(color="#7b61ff", width=1, dash="dot"),
    ), row=1, col=1)

    if harmonic_match is not None:
        _add_harmonic_to_chart(fig, harmonic_match, df, tail_offset)

    # --- ORDER BLOCKS (SMC corrected) ---
    # Bullish OB = bearish candle before bullish impulse → support zone below price
    # Bearish OB = bullish candle before bearish impulse → resistance zone above price
    ob_sets = []
    if "BullishOB" in df.columns:
        for ts, row in df[df["BullishOB"]].tail(3).iterrows():
            ob_sets.append((ts, row, "Bullish OB", "rgba(38,166,154,0.20)", "#26a69a"))
    if "BearishOB" in df.columns:
        for ts, row in df[df["BearishOB"]].tail(3).iterrows():
            ob_sets.append((ts, row, "Bearish OB", "rgba(239,83,80,0.20)", "#ef5350"))

    for ts, row, label, color, border in ob_sets:
        x_end = idx[-1]
        body_top = max(row["Open"], row["Close"])
        body_bot = min(row["Open"], row["Close"])
        fig.add_shape(
            type="rect",
            x0=ts, x1=x_end,
            y0=body_bot, y1=body_top,
            fillcolor=color,
            line=dict(color=border, width=1, dash="dot"),
            row=1, col=1,
        )
        fig.add_annotation(
            x=ts, y=body_top if "Bearish" in label else body_bot,
            text=label,
            showarrow=False,
            font=dict(size=9, color=border),
            xanchor="left",
            row=1, col=1,
        )

    if direcao in {"COMPRA", "VENDA"}:
        # --- SL / TP LINES ---
        sl_value, tp1_value, tp2_value, tp3_value = directional_levels
        lines = [
            (sl_value,  "#ef5350", "SL",  "dash"),
            (tp1_value, "#26a69a", "TP1", "dot"),
            (tp2_value, "#26a69a", "TP2", "dot"),
            (tp3_value, "#26a69a", "TP3", "dashdot"),
        ]
        for price, color, label, dash in lines:
            fig.add_hline(
                y=price,
                line=dict(color=color, width=1, dash=dash),
                annotation_text=f"{label}: {price:.4f}",
                annotation_font=dict(color=color, size=10),
                annotation_position="right",
                row=1, col=1,
            )

        # --- ENTRY SIGNAL ARROW ---
        if direcao == "COMPRA":
            arrow_y = float(df["Low"].iloc[-1]) * 0.9990
            arrow_ay = 40
            arrow_text = "▲ COMPRA"
            arrow_color = "#26a69a"
        else:
            arrow_y = float(df["High"].iloc[-1]) * 1.0010
            arrow_ay = -40
            arrow_text = "▼ VENDA"
            arrow_color = "#ef5350"
        fig.add_annotation(
            x=idx[-1], y=arrow_y,
            text=arrow_text,
            showarrow=True,
            arrowhead=2,
            arrowcolor=arrow_color,
            font=dict(
                color=arrow_color,
                size=12, family="Consolas",
            ),
            ay=arrow_ay, ax=0,
            row=1, col=1,
        )

    # --- RSI ---
    fig.add_trace(go.Scatter(
        x=idx, y=df["RSI"],
        name="RSI",
        line=dict(color="#58a6ff", width=1.5),
    ), row=2, col=1)
    for level, color in [(70, "rgba(239,83,80,0.3)"), (30, "rgba(38,166,154,0.3)")]:
        fig.add_hline(y=level, line=dict(color=color, dash="dot", width=1), row=2, col=1)
    # RSI overbought/oversold fill
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,83,80,0.05)", line_width=0, row=2, col=1)
    fig.add_hrect(y0=0,  y1=30,  fillcolor="rgba(38,166,154,0.05)", line_width=0, row=2, col=1)

    # --- VOLUME ---
    colors = ["#26a69a" if c >= o else "#ef5350"
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=idx, y=df["Volume"],
        name="Volume",
        marker_color=colors,
        showlegend=False,
    ), row=3, col=1)

    # --- LAYOUT ---
    fig.update_layout(
        height=750,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0d1117",
        font=dict(color="#d1d4dc", family="Consolas"),
        xaxis_rangeslider_visible=False,
        legend=dict(
            bgcolor="#161b22",
            bordercolor="#30363d",
            borderwidth=1,
            font=dict(size=11),
        ),
        margin=dict(l=10, r=120, t=40, b=10),
    )
    # Grid styling for all rows
    for i in range(1, 4):
        fig.update_xaxes(
            gridcolor="#1f2937", zeroline=False,
            showspikes=True, spikecolor="#58a6ff", spikemode="across",
            row=i, col=1,
        )
        fig.update_yaxes(
            gridcolor="#1f2937", zeroline=False,
            showspikes=True, spikecolor="#58a6ff",
            row=i, col=1,
        )

    return fig
