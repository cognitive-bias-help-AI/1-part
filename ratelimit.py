"""단일 프로세스 외부 API 호출을 위한 비동기 Token Bucket 제한기."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field


Clock = Callable[[], float]
Sleeper = Callable[[float], Awaitable[None]]


def _require_finite_number(name: str, value: float, *, minimum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}")


@dataclass(frozen=True, slots=True)
class RateLimitConfig:
    """Provider별로 반드시 주입해야 하는 호출 제한 설정."""

    provider: str
    rate_per_second: float
    capacity: int
    max_wait_seconds: float
    increase_observation_count: int
    config_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("provider must be a non-empty string")
        _require_finite_number(
            "rate_per_second", self.rate_per_second, minimum=0.0
        )
        if self.rate_per_second <= 0:
            raise ValueError("rate_per_second must be greater than zero")
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int):
            raise TypeError("capacity must be an integer")
        if self.capacity < 1:
            raise ValueError("capacity must be at least one")
        _require_finite_number(
            "max_wait_seconds", self.max_wait_seconds, minimum=0.0
        )
        if (
            isinstance(self.increase_observation_count, bool)
            or not isinstance(self.increase_observation_count, int)
        ):
            raise TypeError("increase_observation_count must be an integer")
        if self.increase_observation_count < 1:
            raise ValueError("increase_observation_count must be at least one")
        if not isinstance(self.config_id, str) or not self.config_id.strip():
            raise ValueError("config_id must be a non-empty string")


@dataclass(frozen=True, slots=True)
class AcquireResult:
    """실행권 요청 결과."""

    provider: str
    allowed: bool
    waited_seconds: float
    required_wait_seconds: float
    timed_out: bool
    config_id: str


@dataclass(frozen=True, slots=True)
class LimitObservationResult:
    """Provider 응답에서 명시적으로 확인한 제한 정보의 반영 결과."""

    provider: str
    error_code: int | str | None
    message: str | None
    observed_rate_per_second: float | None
    applied_rate_per_second: float
    recommended_wait_seconds: float | None
    remaining_calls: int | None
    window_seconds: float | None
    observed_at: float
    temporary: bool
    applied: bool
    rate_limit_signal: bool
    config_id: str


@dataclass(slots=True)
class _ProviderState:
    config: RateLimitConfig
    rate_per_second: float
    tokens: float
    last_refill: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    blocked_until: float = 0.0
    higher_rate_candidate: float | None = None
    higher_rate_observations: int = 0


class RateLimiter:
    """Provider별 비동기 Token Bucket을 관리한다."""

    def __init__(
        self,
        configs: Iterable[RateLimitConfig],
        *,
        clock: Clock = time.monotonic,
        sleeper: Sleeper = asyncio.sleep,
    ) -> None:
        self._clock = clock
        self._sleeper = sleeper
        self._states: dict[str, _ProviderState] = {}

        for config in configs:
            if config.provider in self._states:
                raise ValueError(
                    f"duplicate rate-limit config for provider: {config.provider}"
                )
            self._states[config.provider] = _ProviderState(
                config=config,
                rate_per_second=float(config.rate_per_second),
                tokens=float(config.capacity),
                last_refill=clock(),
            )

        if not self._states:
            raise ValueError("at least one provider config is required")

    def _state_for(self, provider: str) -> _ProviderState:
        try:
            return self._states[provider]
        except KeyError as exc:
            raise KeyError(
                f"no rate-limit config for provider: {provider}"
            ) from exc

    @staticmethod
    def _refill(state: _ProviderState, now: float) -> None:
        elapsed = max(0.0, now - state.last_refill)
        state.tokens = min(
            float(state.config.capacity),
            state.tokens + elapsed * state.rate_per_second,
        )
        state.last_refill = max(state.last_refill, now)

    async def acquire(self, provider: str, permits: int = 1) -> AcquireResult:
        """필요한 실행권을 얻거나 설정된 최대 대기시간 안에 Timeout한다."""

        state = self._state_for(provider)
        if isinstance(permits, bool) or not isinstance(permits, int):
            raise TypeError("permits must be an integer")
        if permits < 1:
            raise ValueError("permits must be at least one")
        if permits > state.config.capacity:
            raise ValueError("permits cannot exceed provider capacity")

        requested_at = self._clock()
        calculated_wait = 0.0

        async with state.lock:
            while True:
                now = self._clock()
                self._refill(state, now)
                elapsed = max(0.0, now - requested_at)
                cooldown_wait = max(0.0, state.blocked_until - now)

                if state.tokens >= permits and cooldown_wait == 0.0:
                    state.tokens -= permits
                    return AcquireResult(
                        provider=provider,
                        allowed=True,
                        waited_seconds=elapsed,
                        required_wait_seconds=calculated_wait,
                        timed_out=False,
                        config_id=state.config.config_id,
                    )

                token_wait = max(
                    0.0,
                    (permits - state.tokens) / state.rate_per_second,
                )
                wait_for = max(token_wait, cooldown_wait)
                total_required_wait = elapsed + wait_for
                calculated_wait = max(calculated_wait, total_required_wait)

                if total_required_wait > state.config.max_wait_seconds:
                    return AcquireResult(
                        provider=provider,
                        allowed=False,
                        waited_seconds=elapsed,
                        required_wait_seconds=total_required_wait,
                        timed_out=True,
                        config_id=state.config.config_id,
                    )

                await self._sleeper(wait_for)

    async def record_observation(
        self,
        provider: str,
        *,
        observed_rate_per_second: float | None = None,
        remaining_calls: int | None = None,
        window_seconds: float | None = None,
        retry_after_seconds: float | None = None,
        error_code: int | str | None = None,
        message: str | None = None,
        observed_at: float | None = None,
    ) -> LimitObservationResult:
        """응답에 명시된 제한 정보만 Provider 상태에 반영한다."""

        state = self._state_for(provider)

        if observed_rate_per_second is not None:
            _require_finite_number(
                "observed_rate_per_second",
                observed_rate_per_second,
                minimum=0.0,
            )
            if observed_rate_per_second <= 0:
                raise ValueError(
                    "observed_rate_per_second must be greater than zero"
                )
        if remaining_calls is not None:
            if isinstance(remaining_calls, bool) or not isinstance(
                remaining_calls, int
            ):
                raise TypeError("remaining_calls must be an integer")
            if remaining_calls < 0:
                raise ValueError("remaining_calls must be at least zero")
        if window_seconds is not None:
            _require_finite_number(
                "window_seconds", window_seconds, minimum=0.0
            )
            if window_seconds <= 0:
                raise ValueError("window_seconds must be greater than zero")
        if retry_after_seconds is not None:
            _require_finite_number(
                "retry_after_seconds", retry_after_seconds, minimum=0.0
            )
        if observed_at is not None:
            _require_finite_number(
                "observed_at", observed_at, minimum=-math.inf
            )
        if message is not None and not isinstance(message, str):
            raise TypeError("message must be a string or None")

        observation_time = self._clock() if observed_at is None else observed_at
        rate_limit_signal = str(error_code) == "1700"

        async with state.lock:
            self._refill(state, observation_time)
            applied = False
            temporary = False

            if remaining_calls is not None:
                available_tokens = min(
                    state.tokens,
                    float(remaining_calls),
                    float(state.config.capacity),
                )
                if available_tokens < state.tokens:
                    state.tokens = available_tokens
                    applied = True
                temporary = True

            if retry_after_seconds is not None:
                blocked_until = observation_time + retry_after_seconds
                if blocked_until > state.blocked_until:
                    state.blocked_until = blocked_until
                    applied = True
                temporary = True

            if observed_rate_per_second is not None:
                observed_rate = float(observed_rate_per_second)
                if observed_rate < state.rate_per_second:
                    state.rate_per_second = observed_rate
                    state.higher_rate_candidate = None
                    state.higher_rate_observations = 0
                    applied = True
                elif observed_rate > state.rate_per_second:
                    if state.higher_rate_candidate == observed_rate:
                        state.higher_rate_observations += 1
                    else:
                        state.higher_rate_candidate = observed_rate
                        state.higher_rate_observations = 1

                    if (
                        state.higher_rate_observations
                        >= state.config.increase_observation_count
                    ):
                        state.rate_per_second = observed_rate
                        state.higher_rate_candidate = None
                        state.higher_rate_observations = 0
                        applied = True
                    else:
                        temporary = True
                else:
                    state.higher_rate_candidate = None
                    state.higher_rate_observations = 0

            return LimitObservationResult(
                provider=provider,
                error_code=error_code,
                message=message,
                observed_rate_per_second=(
                    None
                    if observed_rate_per_second is None
                    else float(observed_rate_per_second)
                ),
                applied_rate_per_second=state.rate_per_second,
                recommended_wait_seconds=(
                    None
                    if retry_after_seconds is None
                    else float(retry_after_seconds)
                ),
                remaining_calls=remaining_calls,
                window_seconds=(
                    None if window_seconds is None else float(window_seconds)
                ),
                observed_at=observation_time,
                temporary=temporary,
                applied=applied,
                rate_limit_signal=rate_limit_signal,
                config_id=state.config.config_id,
            )


__all__ = [
    "AcquireResult",
    "LimitObservationResult",
    "RateLimitConfig",
    "RateLimiter",
]
