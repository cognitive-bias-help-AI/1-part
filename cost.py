"""실제 모델 Usage를 원화 비용으로 계산하는 독립 모듈."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal


def _validate_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_nonempty_text(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")


def _validate_nonnegative_decimal(name: str, value: Decimal) -> None:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite() or value < 0:
        raise ValueError(f"{name} must be a finite non-negative Decimal")


def _calculate_chars_per_token(usage: TokenUsage) -> Decimal | None:
    if usage.input_chars is None or usage.total_input_tokens == 0:
        return None
    return Decimal(usage.input_chars) / Decimal(usage.total_input_tokens)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """모델 응답에서 받은 실제 토큰 사용량."""

    total_input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    input_chars: int | None = None

    def __post_init__(self) -> None:
        _validate_nonnegative_int("total_input_tokens", self.total_input_tokens)
        _validate_nonnegative_int("cached_input_tokens", self.cached_input_tokens)
        _validate_nonnegative_int("output_tokens", self.output_tokens)
        if self.input_chars is not None:
            _validate_nonnegative_int("input_chars", self.input_chars)
        if self.cached_input_tokens > self.total_input_tokens:
            raise ValueError(
                "cached_input_tokens must not exceed total_input_tokens"
            )


@dataclass(frozen=True, slots=True)
class TokenPricing:
    """호출자가 외부에서 주입하는 원화 토큰 가격표."""

    regular_input_krw: Decimal
    cached_input_krw: Decimal
    output_krw: Decimal
    unit_tokens: int
    version: str

    def __post_init__(self) -> None:
        _validate_nonnegative_decimal(
            "regular_input_krw", self.regular_input_krw
        )
        _validate_nonnegative_decimal("cached_input_krw", self.cached_input_krw)
        _validate_nonnegative_decimal("output_krw", self.output_krw)
        _validate_nonnegative_int("unit_tokens", self.unit_tokens)
        if self.unit_tokens == 0:
            raise ValueError("unit_tokens must be greater than zero")
        _validate_nonempty_text("version", self.version)


@dataclass(frozen=True, slots=True)
class CallCostResult:
    """모델 호출 한 건의 실제 Usage와 비용 계산 결과."""

    model: str
    total_input_tokens: int | None
    regular_input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    regular_input_cost_krw: Decimal | None
    cached_input_cost_krw: Decimal | None
    output_cost_krw: Decimal | None
    total_cost_krw: Decimal | None
    price_version: str | None
    calculable: bool
    unavailable_reason: str | None
    chars_per_token: Decimal | None

    def rounded_costs(
        self,
        decimal_places: int,
        *,
        rounding: str,
    ) -> dict[str, Decimal | None]:
        """표시할 때만 호출자가 지정한 자릿수와 방식으로 반올림한다."""

        _validate_nonnegative_int("decimal_places", decimal_places)
        quantum = Decimal(1).scaleb(-decimal_places)
        exact_costs = {
            "regular_input_cost_krw": self.regular_input_cost_krw,
            "cached_input_cost_krw": self.cached_input_cost_krw,
            "output_cost_krw": self.output_cost_krw,
            "total_cost_krw": self.total_cost_krw,
        }
        return {
            name: (
                None
                if value is None
                else value.quantize(quantum, rounding=rounding)
            )
            for name, value in exact_costs.items()
        }


@dataclass(frozen=True, slots=True)
class ModelCostSummary:
    """모델 또는 슬롯 하나의 토큰·비용 합계."""

    model: str
    call_count: int
    calculable_calls: int
    uncalculable_calls: int
    total_input_tokens: int
    regular_input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    regular_input_cost_krw: Decimal
    cached_input_cost_krw: Decimal
    output_cost_krw: Decimal
    total_cost_krw: Decimal


@dataclass(frozen=True, slots=True)
class CostSummary:
    """실행 전체와 모델별 토큰·비용 집계 결과."""

    call_count: int
    calculable_calls: int
    uncalculable_calls: int
    total_input_tokens: int
    regular_input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    regular_input_cost_krw: Decimal
    cached_input_cost_krw: Decimal
    output_cost_krw: Decimal
    total_cost_krw: Decimal
    cache_input_ratio: Decimal | None
    mean_chars_per_token: Decimal | None
    by_model: dict[str, ModelCostSummary]


def calculate_call_cost(
    model: str,
    usage: TokenUsage | None,
    pricing: TokenPricing | None,
) -> CallCostResult:
    """호출 한 건의 일반·캐시·출력 비용을 정밀하게 계산한다."""

    _validate_nonempty_text("model", model)
    if usage is None:
        return CallCostResult(
            model=model,
            total_input_tokens=None,
            regular_input_tokens=None,
            cached_input_tokens=None,
            output_tokens=None,
            regular_input_cost_krw=None,
            cached_input_cost_krw=None,
            output_cost_krw=None,
            total_cost_krw=None,
            price_version=pricing.version if pricing is not None else None,
            calculable=False,
            unavailable_reason="usage_missing",
            chars_per_token=None,
        )

    regular_input_tokens = usage.total_input_tokens - usage.cached_input_tokens
    if pricing is None:
        return CallCostResult(
            model=model,
            total_input_tokens=usage.total_input_tokens,
            regular_input_tokens=regular_input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            output_tokens=usage.output_tokens,
            regular_input_cost_krw=None,
            cached_input_cost_krw=None,
            output_cost_krw=None,
            total_cost_krw=None,
            price_version=None,
            calculable=False,
            unavailable_reason="pricing_missing",
            chars_per_token=_calculate_chars_per_token(usage),
        )

    unit_tokens = Decimal(pricing.unit_tokens)

    regular_input_cost = (
        Decimal(regular_input_tokens) * pricing.regular_input_krw / unit_tokens
    )
    cached_input_cost = (
        Decimal(usage.cached_input_tokens) * pricing.cached_input_krw / unit_tokens
    )
    output_cost = Decimal(usage.output_tokens) * pricing.output_krw / unit_tokens

    return CallCostResult(
        model=model,
        total_input_tokens=usage.total_input_tokens,
        regular_input_tokens=regular_input_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        output_tokens=usage.output_tokens,
        regular_input_cost_krw=regular_input_cost,
        cached_input_cost_krw=cached_input_cost,
        output_cost_krw=output_cost,
        total_cost_krw=regular_input_cost + cached_input_cost + output_cost,
        price_version=pricing.version,
        calculable=True,
        unavailable_reason=None,
        chars_per_token=_calculate_chars_per_token(usage),
    )


def _sum_cost(
    records: Iterable[CallCostResult],
    field_name: str,
) -> Decimal:
    total = Decimal(0)
    for record in records:
        value = getattr(record, field_name)
        if value is not None:
            total += value
    return total


def _summarize_model(
    model: str,
    records: tuple[CallCostResult, ...],
) -> ModelCostSummary:
    return ModelCostSummary(
        model=model,
        call_count=len(records),
        calculable_calls=sum(record.calculable for record in records),
        uncalculable_calls=sum(not record.calculable for record in records),
        total_input_tokens=sum(record.total_input_tokens or 0 for record in records),
        regular_input_tokens=sum(
            record.regular_input_tokens or 0 for record in records
        ),
        cached_input_tokens=sum(
            record.cached_input_tokens or 0 for record in records
        ),
        output_tokens=sum(record.output_tokens or 0 for record in records),
        regular_input_cost_krw=_sum_cost(records, "regular_input_cost_krw"),
        cached_input_cost_krw=_sum_cost(records, "cached_input_cost_krw"),
        output_cost_krw=_sum_cost(records, "output_cost_krw"),
        total_cost_krw=_sum_cost(records, "total_cost_krw"),
    )


def aggregate_costs(results: Iterable[CallCostResult]) -> CostSummary:
    """호출 결과를 실행 전체와 모델 또는 슬롯별로 집계한다."""

    records = tuple(results)
    total_input_tokens = sum(
        record.total_input_tokens or 0 for record in records
    )
    cached_input_tokens = sum(
        record.cached_input_tokens or 0 for record in records
    )
    chars_per_token_values = tuple(
        record.chars_per_token
        for record in records
        if record.chars_per_token is not None
    )

    by_model = {
        model: _summarize_model(
            model,
            tuple(record for record in records if record.model == model),
        )
        for model in sorted({record.model for record in records})
    }

    return CostSummary(
        call_count=len(records),
        calculable_calls=sum(record.calculable for record in records),
        uncalculable_calls=sum(not record.calculable for record in records),
        total_input_tokens=total_input_tokens,
        regular_input_tokens=sum(
            record.regular_input_tokens or 0 for record in records
        ),
        cached_input_tokens=cached_input_tokens,
        output_tokens=sum(record.output_tokens or 0 for record in records),
        regular_input_cost_krw=_sum_cost(records, "regular_input_cost_krw"),
        cached_input_cost_krw=_sum_cost(records, "cached_input_cost_krw"),
        output_cost_krw=_sum_cost(records, "output_cost_krw"),
        total_cost_krw=_sum_cost(records, "total_cost_krw"),
        cache_input_ratio=(
            Decimal(cached_input_tokens) / Decimal(total_input_tokens)
            if total_input_tokens > 0
            else None
        ),
        mean_chars_per_token=(
            sum(chars_per_token_values, Decimal(0))
            / Decimal(len(chars_per_token_values))
            if chars_per_token_values
            else None
        ),
        by_model=by_model,
    )
