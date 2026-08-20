from decimal import ROUND_HALF_UP, Decimal
import unittest

from cost import TokenPricing, TokenUsage, aggregate_costs, calculate_call_cost


class CostCalculationTests(unittest.TestCase):
    def test_calculates_regular_cached_and_output_costs(self) -> None:
        usage = TokenUsage(
            total_input_tokens=1_000,
            cached_input_tokens=200,
            output_tokens=500,
            input_chars=3_000,
        )
        pricing = TokenPricing(
            regular_input_krw=Decimal("2"),
            cached_input_krw=Decimal("0.5"),
            output_krw=Decimal("8"),
            unit_tokens=1_000,
            version="2026-08-20",
        )

        result = calculate_call_cost("analysis-slot", usage, pricing)

        self.assertEqual(result.model, "analysis-slot")
        self.assertEqual(result.total_input_tokens, 1_000)
        self.assertEqual(result.regular_input_tokens, 800)
        self.assertEqual(result.cached_input_tokens, 200)
        self.assertEqual(result.output_tokens, 500)
        self.assertEqual(result.regular_input_cost_krw, Decimal("1.6"))
        self.assertEqual(result.cached_input_cost_krw, Decimal("0.1"))
        self.assertEqual(result.output_cost_krw, Decimal("4"))
        self.assertEqual(result.total_cost_krw, Decimal("5.7"))
        self.assertEqual(result.price_version, "2026-08-20")
        self.assertTrue(result.calculable)
        self.assertIsNone(result.unavailable_reason)
        self.assertEqual(result.chars_per_token, Decimal("3"))

    def test_rejects_cached_tokens_greater_than_total_input(self) -> None:
        with self.assertRaises(ValueError):
            TokenUsage(
                total_input_tokens=10,
                cached_input_tokens=11,
                output_tokens=0,
            )

    def test_rejects_negative_or_non_integer_usage_values(self) -> None:
        invalid_values = (
            (
                {"total_input_tokens": -1, "cached_input_tokens": 0, "output_tokens": 0},
                "total_input_tokens",
            ),
            (
                {"total_input_tokens": 1, "cached_input_tokens": -1, "output_tokens": 0},
                "cached_input_tokens",
            ),
            (
                {"total_input_tokens": 1, "cached_input_tokens": 0, "output_tokens": -1},
                "output_tokens",
            ),
            (
                {
                "total_input_tokens": 1,
                "cached_input_tokens": 0,
                "output_tokens": 0,
                "input_chars": -1,
                },
                "input_chars",
            ),
        )
        for values, field_name in invalid_values:
            with self.subTest(values=values), self.assertRaisesRegex(
                ValueError, field_name
            ):
                TokenUsage(**values)

        with self.assertRaises(TypeError):
            TokenUsage(total_input_tokens=True, cached_input_tokens=0, output_tokens=0)

    def test_rejects_invalid_pricing_and_empty_model(self) -> None:
        with self.assertRaises(ValueError):
            TokenPricing(
                regular_input_krw=Decimal("-0.1"),
                cached_input_krw=Decimal("0"),
                output_krw=Decimal("0"),
                unit_tokens=1_000,
                version="v1",
            )

        with self.assertRaises(ValueError):
            TokenPricing(
                regular_input_krw=Decimal("0"),
                cached_input_krw=Decimal("0"),
                output_krw=Decimal("0"),
                unit_tokens=0,
                version="v1",
            )

        with self.assertRaises(ValueError):
            TokenPricing(
                regular_input_krw=Decimal("0"),
                cached_input_krw=Decimal("0"),
                output_krw=Decimal("0"),
                unit_tokens=1_000,
                version=" ",
            )

        usage = TokenUsage(0, 0, 0)
        pricing = TokenPricing(
            Decimal("0"), Decimal("0"), Decimal("0"), 1_000, "v1"
        )
        with self.assertRaises(ValueError):
            calculate_call_cost(" ", usage, pricing)

    def test_does_not_calculate_chars_per_token_when_input_is_zero(self) -> None:
        usage = TokenUsage(
            total_input_tokens=0,
            cached_input_tokens=0,
            output_tokens=10,
            input_chars=100,
        )
        pricing = TokenPricing(
            Decimal("2"), Decimal("0.5"), Decimal("8"), 1_000, "v1"
        )

        result = calculate_call_cost("analysis-slot", usage, pricing)

        self.assertIsNone(result.chars_per_token)
        self.assertEqual(result.total_cost_krw, Decimal("0.08"))

    def test_missing_usage_is_not_estimated(self) -> None:
        pricing = TokenPricing(
            Decimal("2"), Decimal("0.5"), Decimal("8"), 1_000, "v1"
        )

        result = calculate_call_cost("analysis-slot", None, pricing)

        self.assertEqual(result.model, "analysis-slot")
        self.assertFalse(result.calculable)
        self.assertEqual(result.unavailable_reason, "usage_missing")
        self.assertEqual(result.price_version, "v1")
        self.assertIsNone(result.total_input_tokens)
        self.assertIsNone(result.regular_input_tokens)
        self.assertIsNone(result.cached_input_tokens)
        self.assertIsNone(result.output_tokens)
        self.assertIsNone(result.total_cost_krw)
        self.assertIsNone(result.chars_per_token)

    def test_missing_pricing_is_not_filled_for_unknown_model(self) -> None:
        usage = TokenUsage(
            total_input_tokens=100,
            cached_input_tokens=20,
            output_tokens=10,
            input_chars=250,
        )

        result = calculate_call_cost("unknown-model", usage, None)

        self.assertFalse(result.calculable)
        self.assertEqual(result.unavailable_reason, "pricing_missing")
        self.assertEqual(result.total_input_tokens, 100)
        self.assertEqual(result.regular_input_tokens, 80)
        self.assertEqual(result.cached_input_tokens, 20)
        self.assertEqual(result.output_tokens, 10)
        self.assertIsNone(result.total_cost_krw)
        self.assertIsNone(result.price_version)
        self.assertEqual(result.chars_per_token, Decimal("2.5"))

    def test_calculates_a_call_with_zero_cached_input(self) -> None:
        usage = TokenUsage(500, 0, 100)
        pricing = TokenPricing(
            Decimal("2"), Decimal("0.5"), Decimal("8"), 1_000, "v1"
        )

        result = calculate_call_cost("analysis-slot", usage, pricing)

        self.assertEqual(result.regular_input_tokens, 500)
        self.assertEqual(result.cached_input_cost_krw, Decimal("0"))
        self.assertEqual(result.total_cost_krw, Decimal("1.8"))

    def test_same_usage_and_pricing_always_produce_the_same_result(self) -> None:
        usage = TokenUsage(1_000, 200, 500, 3_000)
        pricing = TokenPricing(
            Decimal("2"), Decimal("0.5"), Decimal("8"), 1_000, "v1"
        )

        first = calculate_call_cost("analysis-slot", usage, pricing)
        second = calculate_call_cost("analysis-slot", usage, pricing)

        self.assertEqual(first, second)

    def test_rounds_only_when_display_precision_and_mode_are_explicit(self) -> None:
        result = calculate_call_cost(
            "analysis-slot",
            TokenUsage(333, 0, 333),
            TokenPricing(
                Decimal("1"), Decimal("0"), Decimal("1"), 1_000, "v1"
            ),
        )

        displayed = result.rounded_costs(
            decimal_places=2,
            rounding=ROUND_HALF_UP,
        )

        self.assertEqual(result.total_cost_krw, Decimal("0.666"))
        self.assertEqual(displayed["regular_input_cost_krw"], Decimal("0.33"))
        self.assertEqual(displayed["cached_input_cost_krw"], Decimal("0.00"))
        self.assertEqual(displayed["output_cost_krw"], Decimal("0.33"))
        self.assertEqual(displayed["total_cost_krw"], Decimal("0.67"))


class CostAggregationTests(unittest.TestCase):
    def test_aggregates_run_and_model_totals(self) -> None:
        pricing = TokenPricing(
            Decimal("2"), Decimal("0.5"), Decimal("8"), 1_000, "v1"
        )
        first = calculate_call_cost(
            "analysis-slot", TokenUsage(1_000, 200, 500, 3_000), pricing
        )
        second = calculate_call_cost(
            "analysis-slot", TokenUsage(1_000, 200, 500, 4_000), pricing
        )
        missing = calculate_call_cost("missing-slot", None, pricing)

        summary = aggregate_costs([first, second, missing])

        self.assertEqual(summary.call_count, 3)
        self.assertEqual(summary.calculable_calls, 2)
        self.assertEqual(summary.uncalculable_calls, 1)
        self.assertEqual(summary.total_input_tokens, 2_000)
        self.assertEqual(summary.regular_input_tokens, 1_600)
        self.assertEqual(summary.cached_input_tokens, 400)
        self.assertEqual(summary.output_tokens, 1_000)
        self.assertEqual(summary.regular_input_cost_krw, Decimal("3.2"))
        self.assertEqual(summary.cached_input_cost_krw, Decimal("0.2"))
        self.assertEqual(summary.output_cost_krw, Decimal("8"))
        self.assertEqual(summary.total_cost_krw, Decimal("11.4"))
        self.assertEqual(summary.cache_input_ratio, Decimal("0.2"))
        self.assertEqual(summary.mean_chars_per_token, Decimal("3.5"))
        self.assertEqual(list(summary.by_model), ["analysis-slot", "missing-slot"])

        analysis = summary.by_model["analysis-slot"]
        self.assertEqual(analysis.call_count, 2)
        self.assertEqual(analysis.calculable_calls, 2)
        self.assertEqual(analysis.uncalculable_calls, 0)
        self.assertEqual(analysis.total_input_tokens, 2_000)
        self.assertEqual(analysis.cached_input_tokens, 400)
        self.assertEqual(analysis.total_cost_krw, Decimal("11.4"))

        missing_model = summary.by_model["missing-slot"]
        self.assertEqual(missing_model.call_count, 1)
        self.assertEqual(missing_model.uncalculable_calls, 1)
        self.assertEqual(missing_model.total_input_tokens, 0)
        self.assertEqual(missing_model.total_cost_krw, Decimal("0"))


if __name__ == "__main__":
    unittest.main()
