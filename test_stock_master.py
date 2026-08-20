import unittest

import stock_master as stock_module
from stock_master import (
    EmptyReason,
    MatchType,
    ResultKind,
    StockMaster,
    StockMasterDataError,
    StockMasterLoadError,
    StockRecord,
)


class ExactMatchTests(unittest.TestCase):
    def setUp(self):
        self.master = StockMaster(
            [
                StockRecord("005930", "삼성전자", "KOSPI"),
                StockRecord("006400", "삼성SDI", "KOSPI"),
                StockRecord("000660", "SK하이닉스", "KOSPI"),
            ],
            aliases={"삼전": "005930"},
        )

    def test_exact_code_has_highest_priority(self):
        master = StockMaster(
            [
                StockRecord("005930", "삼성전자", "KOSPI"),
                StockRecord("111111", "005930", "KOSDAQ"),
                StockRecord("000660", "SK하이닉스", "KOSPI"),
            ],
            aliases={"005930": "000660"},
        )

        result = master.search(" 005930 ", limit=5)

        self.assertEqual(ResultKind.RESOLVED, result.kind)
        self.assertIsNotNone(result.resolved)
        self.assertEqual("005930", result.resolved.stock.code)
        self.assertEqual(MatchType.EXACT_CODE, result.resolved.match_type)

    def test_exact_official_name_is_resolved(self):
        result = self.master.search("삼성전자", limit=5)

        self.assertEqual(ResultKind.RESOLVED, result.kind)
        self.assertIsNotNone(result.resolved)
        self.assertEqual("005930", result.resolved.stock.code)
        self.assertEqual(MatchType.EXACT_NAME, result.resolved.match_type)

    def test_empty_query_and_no_match_have_distinct_reasons(self):
        empty = self.master.search(" \t ", limit=5)
        missing = self.master.search("없는회사", limit=5)

        self.assertEqual(ResultKind.EMPTY, empty.kind)
        self.assertEqual(EmptyReason.EMPTY_QUERY, empty.reason)
        self.assertEqual(ResultKind.EMPTY, missing.kind)
        self.assertEqual(EmptyReason.NOT_FOUND, missing.reason)

    def test_english_case_and_repeated_spaces_are_normalized_for_comparison(self):
        master = StockMaster(
            [StockRecord("900001", "Alpha Tech", "KOSDAQ")]
        )

        result = master.search("  alpha   TECH  ", limit=5)

        self.assertEqual(ResultKind.RESOLVED, result.kind)
        self.assertIsNotNone(result.resolved)
        self.assertEqual("900001", result.resolved.stock.code)
        self.assertEqual(MatchType.EXACT_NAME, result.resolved.match_type)


class CandidateSearchTests(unittest.TestCase):
    def setUp(self):
        self.master = StockMaster(
            [
                StockRecord("005930", "삼성전자", "KOSPI"),
                StockRecord("006400", "삼성SDI", "KOSPI"),
                StockRecord("111111", "ㅅㅅ테크", "KOSDAQ"),
                StockRecord("000660", "SK하이닉스", "KOSPI"),
            ]
        )

    def test_name_prefix_returns_deterministically_sorted_candidates(self):
        result = self.master.search("삼성", limit=5)

        self.assertEqual(ResultKind.CANDIDATES, result.kind)
        self.assertEqual(
            ["006400", "005930"],
            [candidate.stock.code for candidate in result.candidates],
        )
        self.assertTrue(
            all(
                candidate.match_type is MatchType.NAME_PREFIX
                for candidate in result.candidates
            )
        )

    def test_initials_search_returns_candidates(self):
        result = self.master.search(" ㅅㅅㅈㅈ ", limit=5)

        self.assertEqual(ResultKind.CANDIDATES, result.kind)
        self.assertEqual(
            ["005930"],
            [candidate.stock.code for candidate in result.candidates],
        )
        self.assertEqual(MatchType.INITIALS, result.candidates[0].match_type)

    def test_duplicate_candidates_are_removed_and_stronger_match_is_retained(self):
        result = self.master.search("ㅅㅅ", limit=10)

        codes = [candidate.stock.code for candidate in result.candidates]
        self.assertEqual(1, codes.count("111111"))
        duplicate_source = next(
            candidate for candidate in result.candidates if candidate.stock.code == "111111"
        )
        self.assertEqual(MatchType.NAME_PREFIX, duplicate_source.match_type)

    def test_limit_marks_truncation(self):
        result = self.master.search("삼성", limit=1)

        self.assertEqual(["006400"], [item.stock.code for item in result.candidates])
        self.assertTrue(result.truncated)

    def test_market_filters_are_applied_to_candidates(self):
        result = self.master.search(
            "ㅅㅅ",
            limit=10,
            include_markets={"KOSPI"},
            exclude_markets={"KOSDAQ"},
        )

        self.assertEqual(
            ["006400", "005930"],
            [candidate.stock.code for candidate in result.candidates],
        )


class AliasAndDataIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.master = StockMaster(
            [
                StockRecord("005930", "삼성전자", "KOSPI"),
                StockRecord(
                    "100001",
                    "에이원",
                    "KOSDAQ",
                    management_status="관리",
                    trading_status="거래정지",
                ),
                StockRecord("100002", "에이투", "KOSDAQ"),
            ],
            aliases={"삼전": "005930", "유령": "999999"},
        )

    def test_valid_alias_resolves_only_to_its_master_record(self):
        result = self.master.search("삼전", limit=5)

        self.assertEqual(ResultKind.RESOLVED, result.kind)
        self.assertIsNotNone(result.resolved)
        self.assertEqual("005930", result.resolved.stock.code)
        self.assertEqual(MatchType.EXACT_ALIAS, result.resolved.match_type)

    def test_alias_target_missing_from_master_has_distinct_empty_reason(self):
        result = self.master.search("유령", limit=5)

        self.assertEqual(ResultKind.EMPTY, result.kind)
        self.assertEqual(EmptyReason.INVALID_ALIAS_TARGET, result.reason)

    def test_management_and_trading_status_are_preserved_in_candidates(self):
        result = self.master.search("에이", limit=5)

        self.assertEqual(ResultKind.CANDIDATES, result.kind)
        self.assertEqual("관리", result.candidates[0].stock.management_status)
        self.assertEqual("거래정지", result.candidates[0].stock.trading_status)

    def test_duplicate_normalized_code_is_rejected_as_data_error(self):
        with self.assertRaises(StockMasterDataError):
            StockMaster(
                [
                    StockRecord("005930", "삼성전자", "KOSPI"),
                    StockRecord(" 005930 ", "중복종목", "KOSDAQ"),
                ]
            )

    def test_missing_required_record_field_is_rejected_as_data_error(self):
        with self.assertRaises(StockMasterDataError):
            StockMaster([StockRecord("005930", "", "KOSPI")])

    def test_loader_failure_is_not_reported_as_normal_empty_search(self):
        def broken_loader():
            raise OSError("fixture unavailable")

        with self.assertRaises(StockMasterLoadError):
            stock_module.StockMaster.from_loader(broken_loader)

    def test_successful_empty_load_returns_normal_not_found_result(self):
        master = stock_module.StockMaster.from_loader(lambda: [])

        result = master.search("미등록", limit=5)

        self.assertEqual(ResultKind.EMPTY, result.kind)
        self.assertEqual(EmptyReason.NOT_FOUND, result.reason)


if __name__ == "__main__":
    unittest.main()
