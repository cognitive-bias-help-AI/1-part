import asyncio
import unittest

from ratelimit import RateLimitConfig, RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.current = 0.0
        self.sleep_calls: list[float] = []

    def now(self) -> float:
        return self.current

    async def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        self.current += seconds
        await asyncio.sleep(0)


def make_config(
    provider: str = "kiwoom",
    *,
    rate_per_second: float = 2.0,
    capacity: int = 1,
    max_wait_seconds: float = 2.0,
    increase_observation_count: int = 2,
) -> RateLimitConfig:
    return RateLimitConfig(
        provider=provider,
        rate_per_second=rate_per_second,
        capacity=capacity,
        max_wait_seconds=max_wait_seconds,
        increase_observation_count=increase_observation_count,
        config_id=f"{provider}-test-config",
    )


class RateLimiterAcquireTests(unittest.IsolatedAsyncioTestCase):
    async def test_allows_immediately_when_a_token_is_available(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config()], clock=clock.now, sleeper=clock.sleep
        )

        result = await limiter.acquire("kiwoom")

        self.assertTrue(result.allowed)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.waited_seconds, 0.0)
        self.assertEqual(result.required_wait_seconds, 0.0)
        self.assertEqual(result.config_id, "kiwoom-test-config")
        self.assertEqual(clock.sleep_calls, [])

    async def test_waits_only_for_the_time_needed_to_refill_tokens(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config()], clock=clock.now, sleeper=clock.sleep
        )
        await limiter.acquire("kiwoom")

        result = await limiter.acquire("kiwoom")

        self.assertTrue(result.allowed)
        self.assertFalse(result.timed_out)
        self.assertAlmostEqual(result.waited_seconds, 0.5)
        self.assertAlmostEqual(result.required_wait_seconds, 0.5)
        self.assertEqual(clock.sleep_calls, [0.5])

    async def test_unknown_provider_is_not_given_an_implicit_default(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config()], clock=clock.now, sleeper=clock.sleep
        )

        with self.assertRaises(KeyError):
            await limiter.acquire("unconfigured-provider")

    async def test_returns_timeout_without_sleeping_past_the_maximum(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config(rate_per_second=1.0, max_wait_seconds=0.25)],
            clock=clock.now,
            sleeper=clock.sleep,
        )
        await limiter.acquire("kiwoom")

        result = await limiter.acquire("kiwoom")

        self.assertFalse(result.allowed)
        self.assertTrue(result.timed_out)
        self.assertEqual(result.waited_seconds, 0.0)
        self.assertAlmostEqual(result.required_wait_seconds, 1.0)
        self.assertEqual(clock.sleep_calls, [])

    async def test_concurrent_requests_do_not_exceed_the_configured_rate(
        self,
    ) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config(rate_per_second=2.0, max_wait_seconds=2.0)],
            clock=clock.now,
            sleeper=clock.sleep,
        )

        async def acquire_and_record_time() -> tuple[float, bool]:
            result = await limiter.acquire("kiwoom")
            return clock.now(), result.allowed

        acquisitions = await asyncio.gather(
            acquire_and_record_time(),
            acquire_and_record_time(),
            acquire_and_record_time(),
        )

        acquisition_times = sorted(time for time, _ in acquisitions)
        self.assertTrue(all(allowed for _, allowed in acquisitions))
        self.assertEqual(acquisition_times, [0.0, 0.5, 1.0])
        self.assertEqual(clock.sleep_calls, [0.5, 0.5])


class RateLimiterObservationTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_after_takes_priority_over_the_internal_wait(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config(rate_per_second=1.0, max_wait_seconds=3.0)],
            clock=clock.now,
            sleeper=clock.sleep,
        )
        await limiter.acquire("kiwoom")

        observation = await limiter.record_observation(
            "kiwoom", retry_after_seconds=2.0, error_code=1700
        )
        result = await limiter.acquire("kiwoom")

        self.assertTrue(observation.applied)
        self.assertTrue(observation.temporary)
        self.assertEqual(observation.recommended_wait_seconds, 2.0)
        self.assertTrue(result.allowed)
        self.assertAlmostEqual(result.waited_seconds, 2.0)
        self.assertEqual(clock.sleep_calls, [2.0])

    async def test_lower_rate_is_applied_immediately(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config(rate_per_second=4.0, max_wait_seconds=2.0)],
            clock=clock.now,
            sleeper=clock.sleep,
        )

        observation = await limiter.record_observation(
            "kiwoom", observed_rate_per_second=1.0
        )
        await limiter.acquire("kiwoom")
        result = await limiter.acquire("kiwoom")

        self.assertTrue(observation.applied)
        self.assertFalse(observation.temporary)
        self.assertEqual(observation.applied_rate_per_second, 1.0)
        self.assertAlmostEqual(result.waited_seconds, 1.0)

    async def test_higher_rate_waits_for_the_observation_threshold(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [
                make_config(
                    rate_per_second=1.0,
                    max_wait_seconds=2.0,
                    increase_observation_count=2,
                )
            ],
            clock=clock.now,
            sleeper=clock.sleep,
        )

        first = await limiter.record_observation(
            "kiwoom", observed_rate_per_second=4.0
        )
        second = await limiter.record_observation(
            "kiwoom", observed_rate_per_second=4.0
        )
        await limiter.acquire("kiwoom")
        result = await limiter.acquire("kiwoom")

        self.assertFalse(first.applied)
        self.assertTrue(first.temporary)
        self.assertEqual(first.applied_rate_per_second, 1.0)
        self.assertTrue(second.applied)
        self.assertFalse(second.temporary)
        self.assertEqual(second.applied_rate_per_second, 4.0)
        self.assertAlmostEqual(result.waited_seconds, 0.25)

    async def test_only_confirmed_kiwoom_code_is_a_rate_limit_signal(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config()], clock=clock.now, sleeper=clock.sleep
        )

        confirmed = await limiter.record_observation(
            "kiwoom", error_code=1700, message="rate limited"
        )
        unconfirmed = [
            await limiter.record_observation("kiwoom", error_code=code)
            for code in (1687, 1701, 1702)
        ]

        self.assertTrue(confirmed.rate_limit_signal)
        self.assertFalse(confirmed.applied)
        self.assertIsNone(confirmed.recommended_wait_seconds)
        self.assertEqual(confirmed.applied_rate_per_second, 2.0)
        self.assertTrue(all(not item.rate_limit_signal for item in unconfirmed))

    async def test_provider_states_are_isolated(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config("alpha"), make_config("beta")],
            clock=clock.now,
            sleeper=clock.sleep,
        )

        await limiter.record_observation("alpha", retry_after_seconds=1.0)
        beta_result = await limiter.acquire("beta")
        alpha_result = await limiter.acquire("alpha")

        self.assertTrue(beta_result.allowed)
        self.assertEqual(beta_result.waited_seconds, 0.0)
        self.assertEqual(beta_result.config_id, "beta-test-config")
        self.assertAlmostEqual(alpha_result.waited_seconds, 1.0)
        self.assertEqual(clock.sleep_calls, [1.0])

    async def test_explicit_remaining_calls_reduce_available_tokens_only(
        self,
    ) -> None:
        clock = FakeClock()
        limiter = RateLimiter(
            [make_config(rate_per_second=2.0, capacity=3)],
            clock=clock.now,
            sleeper=clock.sleep,
        )

        observation = await limiter.record_observation(
            "kiwoom", remaining_calls=0, window_seconds=1.0
        )
        result = await limiter.acquire("kiwoom")

        self.assertTrue(observation.applied)
        self.assertTrue(observation.temporary)
        self.assertEqual(observation.remaining_calls, 0)
        self.assertEqual(observation.window_seconds, 1.0)
        self.assertEqual(observation.applied_rate_per_second, 2.0)
        self.assertAlmostEqual(result.waited_seconds, 0.5)


if __name__ == "__main__":
    unittest.main()
