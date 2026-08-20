from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from kiwoom import (
    Environment,
    ErrorCategory,
    KiwoomAdapter,
    KiwoomCredentials,
    KiwoomRequest,
    ResultStatus,
)


class NoCallHttpClient:
    def __init__(self) -> None:
        self.calls: list[object] = []

    async def post(self, url: str, *, headers: dict[str, str], json: dict[str, str]):
        self.calls.append((url, headers, json))
        raise AssertionError("입력 검증 실패 요청은 HTTP Client에 도달하면 안 됩니다")


@dataclass
class FakeHttpResponse:
    body: dict[str, Any]
    status_code: int = 200
    headers: dict[str, str] = field(default_factory=dict)

    def json(self) -> dict[str, Any]:
        return dict(self.body)


class RecordingHttpClient:
    def __init__(self, *responses: FakeHttpResponse | BaseException) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def post(self, url: str, *, headers: dict[str, str], json: dict[str, str]):
        self.calls.append(
            {"url": url, "headers": dict(headers), "json": dict(json)}
        )
        if not self.responses:
            raise AssertionError("준비된 HTTP 응답보다 많은 요청이 발생했습니다")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class MutableClock:
    def __init__(self, current: datetime) -> None:
        self.current = current

    def now(self) -> datetime:
        return self.current


SEOUL = timezone(timedelta(hours=9))


def token_response(
    token: str = "test-token",
    expires_dt: str = "20260821090000",
) -> FakeHttpResponse:
    return FakeHttpResponse(
        {
            "expires_dt": expires_dt,
            "token_type": "bearer",
            "token": token,
            "return_code": 0,
            "return_msg": "정상적으로 처리되었습니다",
        }
    )


def empty_daily_response() -> FakeHttpResponse:
    return FakeHttpResponse(
        {
            "stk_cd": "005930",
            "stk_dt_pole_chart_qry": [],
            "return_code": 0,
            "return_msg": "",
        },
        headers={"api-id": "ka10081", "cont-yn": "N"},
    )


class RequestValidationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.http = NoCallHttpClient()
        self.adapter = KiwoomAdapter(
            self.http,
            KiwoomCredentials("test-app-key", "test-secret-key"),
        )

    async def test_rejects_unsupported_tr_before_http(self) -> None:
        result = await self.adapter.request(
            KiwoomRequest("ka99999", {}, Environment.MOCK)
        )

        self.assertEqual(result.status, ResultStatus.ERROR)
        self.assertEqual(result.error.category, ErrorCategory.INVALID_REQUEST)
        self.assertEqual(self.http.calls, [])

    async def test_rejects_missing_required_parameter_before_http(self) -> None:
        result = await self.adapter.request(
            KiwoomRequest(
                "ka10081",
                {"stk_cd": "005930"},
                Environment.MOCK,
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.INVALID_REQUEST)
        self.assertIn("base_dt", result.error.message)
        self.assertEqual(self.http.calls, [])

    async def test_rejects_unknown_parameter_before_http(self) -> None:
        result = await self.adapter.request(
            KiwoomRequest(
                "ka10007",
                {"stk_cd": "005930", "guessed_field": "value"},
                Environment.MOCK,
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.INVALID_REQUEST)
        self.assertIn("guessed_field", result.error.message)
        self.assertEqual(self.http.calls, [])

    async def test_rejects_invalid_stock_code_before_http(self) -> None:
        result = await self.adapter.request(
            KiwoomRequest(
                "ka10007",
                {"stk_cd": "삼성전자"},
                Environment.MOCK,
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.INVALID_REQUEST)
        self.assertIn("stk_cd", result.error.message)
        self.assertEqual(self.http.calls, [])

    async def test_rejects_invalid_calendar_date_before_http(self) -> None:
        result = await self.adapter.request(
            KiwoomRequest(
                "ka10081",
                {
                    "stk_cd": "005930",
                    "base_dt": "20260230",
                    "upd_stkpc_tp": "1",
                },
                Environment.MOCK,
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.INVALID_REQUEST)
        self.assertIn("base_dt", result.error.message)
        self.assertEqual(self.http.calls, [])

    async def test_rejects_continuation_without_next_key_before_http(self) -> None:
        result = await self.adapter.request(
            KiwoomRequest(
                "ka10007",
                {"stk_cd": "005930"},
                Environment.MOCK,
                continuation=True,
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.INVALID_REQUEST)
        self.assertIn("next_key", result.error.message)
        self.assertEqual(self.http.calls, [])

    async def test_rejects_next_key_without_continuation_before_http(self) -> None:
        result = await self.adapter.request(
            KiwoomRequest(
                "ka10007",
                {"stk_cd": "005930"},
                Environment.MOCK,
                next_key="NEXT-1",
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.INVALID_REQUEST)
        self.assertIn("continuation", result.error.message)
        self.assertEqual(self.http.calls, [])

    async def test_rejects_unknown_environment_before_http(self) -> None:
        result = await self.adapter.request(
            KiwoomRequest(
                "ka10007",
                {"stk_cd": "005930"},
                "paper",  # type: ignore[arg-type]
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.INVALID_REQUEST)
        self.assertIn("environment", result.error.message)
        self.assertEqual(self.http.calls, [])


class AuthenticationAndRequestAssemblyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.clock = MutableClock(datetime(2026, 8, 20, 9, 0, tzinfo=SEOUL))
        self.credentials = KiwoomCredentials("APP-SECRET", "KEY-SECRET")

    @staticmethod
    def daily_request(
        environment: Environment = Environment.MOCK,
        *,
        continuation: bool = False,
        next_key: str | None = None,
    ) -> KiwoomRequest:
        return KiwoomRequest(
            "ka10081",
            {
                "stk_cd": "005930",
                "base_dt": "20260820",
                "upd_stkpc_tp": "1",
            },
            environment,
            continuation=continuation,
            next_key=next_key,
        )

    def test_credentials_repr_redacts_secrets(self) -> None:
        representation = repr(self.credentials)

        self.assertNotIn("APP-SECRET", representation)
        self.assertNotIn("KEY-SECRET", representation)

    async def test_authenticate_stores_token_without_returning_it(self) -> None:
        http = RecordingHttpClient(token_response())
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        result = await adapter.authenticate(Environment.MOCK)

        self.assertEqual(result.status, ResultStatus.SUCCESS)
        self.assertEqual(
            http.calls[0]["url"], "https://mockapi.kiwoom.com/oauth2/token"
        )
        self.assertEqual(
            http.calls[0]["json"],
            {
                "grant_type": "client_credentials",
                "appkey": "APP-SECRET",
                "secretkey": "KEY-SECRET",
            },
        )
        self.assertNotIn("test-token", repr(result))
        self.assertNotIn("APP-SECRET", repr(result))
        self.assertNotIn("KEY-SECRET", repr(result))

    async def test_authenticate_sanitizes_success_reference_message(self) -> None:
        response = token_response()
        response.body["return_msg"] = (
            "발급 APP-SECRET KEY-SECRET token=test-token"
        )
        http = RecordingHttpClient(response)
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        result = await adapter.authenticate(Environment.MOCK)

        self.assertNotIn("APP-SECRET", repr(result))
        self.assertNotIn("KEY-SECRET", repr(result))
        self.assertNotIn("test-token", repr(result))

    async def test_builds_mock_ka10081_request_after_authentication(self) -> None:
        http = RecordingHttpClient(token_response(), empty_daily_response())
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        result = await adapter.request(self.daily_request())

        call = http.calls[1]
        self.assertEqual(
            call["url"], "https://mockapi.kiwoom.com/api/dostk/chart"
        )
        self.assertEqual(
            call["headers"],
            {
                "Content-Type": "application/json;charset=UTF-8",
                "authorization": "Bearer test-token",
                "api-id": "ka10081",
            },
        )
        self.assertEqual(
            call["json"],
            {
                "stk_cd": "005930",
                "base_dt": "20260820",
                "upd_stkpc_tp": "1",
            },
        )
        self.assertNotIn("APP-SECRET", repr(result))
        self.assertNotIn("KEY-SECRET", repr(result))
        self.assertNotIn("test-token", repr(result))

    async def test_uses_production_domain_when_requested(self) -> None:
        http = RecordingHttpClient(token_response(), empty_daily_response())
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        await adapter.request(self.daily_request(Environment.PRODUCTION))

        self.assertEqual(
            http.calls[0]["url"], "https://api.kiwoom.com/oauth2/token"
        )
        self.assertEqual(
            http.calls[1]["url"], "https://api.kiwoom.com/api/dostk/chart"
        )

    async def test_builds_official_request_for_each_supported_tr(self) -> None:
        cases = (
            (
                KiwoomRequest(
                    "ka10007", {"stk_cd": "039490_NX"}, Environment.MOCK
                ),
                "/api/dostk/mrkcond",
                {"return_code": 0, "return_msg": ""},
            ),
            (
                KiwoomRequest(
                    "ka10081",
                    {
                        "stk_cd": "005930",
                        "base_dt": "20260820",
                        "upd_stkpc_tp": "1",
                    },
                    Environment.MOCK,
                ),
                "/api/dostk/chart",
                {
                    "stk_cd": "005930",
                    "stk_dt_pole_chart_qry": [],
                    "return_code": 0,
                    "return_msg": "",
                },
            ),
            (
                KiwoomRequest(
                    "ka10059",
                    {
                        "dt": "20260820",
                        "stk_cd": "005930",
                        "amt_qty_tp": "1",
                        "trde_tp": "0",
                        "unit_tp": "1000",
                    },
                    Environment.MOCK,
                ),
                "/api/dostk/stkinfo",
                {"stk_invsr_orgn": [], "return_code": 0, "return_msg": ""},
            ),
            (
                KiwoomRequest(
                    "ka10099", {"mrkt_tp": "0"}, Environment.MOCK
                ),
                "/api/dostk/stkinfo",
                {"list": [], "return_code": 0, "return_msg": ""},
            ),
        )

        for request, path, response_body in cases:
            with self.subTest(tr=request.tr):
                http = RecordingHttpClient(
                    token_response(), FakeHttpResponse(response_body)
                )
                adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

                await adapter.request(request)

                data_call = http.calls[1]
                self.assertEqual(
                    data_call["url"], "https://mockapi.kiwoom.com" + path
                )
                self.assertEqual(data_call["headers"]["api-id"], request.tr)
                self.assertEqual(
                    data_call["headers"]["Content-Type"],
                    "application/json;charset=UTF-8",
                )
                self.assertEqual(data_call["json"], dict(request.params))

    async def test_adds_continuation_headers_only_for_next_page(self) -> None:
        http = RecordingHttpClient(token_response(), empty_daily_response())
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        await adapter.request(
            self.daily_request(continuation=True, next_key="NEXT-1")
        )

        headers = http.calls[1]["headers"]
        self.assertEqual(headers["cont-yn"], "Y")
        self.assertEqual(headers["next-key"], "NEXT-1")

    async def test_reuses_unexpired_token_for_same_environment(self) -> None:
        http = RecordingHttpClient(
            token_response(),
            empty_daily_response(),
            empty_daily_response(),
        )
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        await adapter.request(self.daily_request())
        await adapter.request(self.daily_request())

        token_calls = [call for call in http.calls if call["url"].endswith("/token")]
        self.assertEqual(len(token_calls), 1)
        self.assertEqual(len(http.calls), 3)

    async def test_refreshes_token_before_expiry(self) -> None:
        http = RecordingHttpClient(
            token_response("first-token", "20260820100000"),
            empty_daily_response(),
            token_response("second-token", "20260820110000"),
            empty_daily_response(),
        )
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        await adapter.request(self.daily_request())
        self.clock.current = datetime(2026, 8, 20, 9, 59, 30, tzinfo=SEOUL)
        await adapter.request(self.daily_request())

        token_calls = [call for call in http.calls if call["url"].endswith("/token")]
        self.assertEqual(len(token_calls), 2)
        self.assertEqual(
            http.calls[3]["headers"]["authorization"], "Bearer second-token"
        )

    async def test_interprets_provider_expiry_as_korea_time(self) -> None:
        utc_clock = MutableClock(
            datetime(2026, 8, 20, 0, 0, tzinfo=timezone.utc)
        )
        http = RecordingHttpClient(
            token_response("first-token", "20260820100000"),
            empty_daily_response(),
            token_response("second-token", "20260820110000"),
            empty_daily_response(),
        )
        adapter = KiwoomAdapter(http, self.credentials, clock=utc_clock)

        await adapter.request(self.daily_request())
        utc_clock.current = datetime(2026, 8, 20, 0, 59, 30, tzinfo=timezone.utc)
        await adapter.request(self.daily_request())

        token_calls = [call for call in http.calls if call["url"].endswith("/token")]
        self.assertEqual(len(token_calls), 2)


class ResponseNormalizationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.clock = MutableClock(datetime(2026, 8, 20, 9, 0, tzinfo=SEOUL))
        self.credentials = KiwoomCredentials("APP-SECRET", "KEY-SECRET")

    async def execute(
        self,
        request: KiwoomRequest,
        body: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ):
        response = FakeHttpResponse(
            body,
            headers=headers or {"api-id": request.tr, "cont-yn": "N"},
        )
        http = RecordingHttpClient(token_response(), response)
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)
        return await adapter.request(request)

    async def test_normalizes_current_quote(self) -> None:
        request = KiwoomRequest(
            "ka10007", {"stk_cd": "005930"}, Environment.MOCK
        )
        result = await self.execute(
            request,
            {
                "stk_cd": "005930",
                "date": "20260820",
                "tm": "153000",
                "cur_prc": "-00070500",
                "open_pric": "+00070000",
                "high_pric": "+00071000",
                "low_pric": "-00069500",
                "trde_qty": "001234567",
                "trde_prica": "000012345",
                "return_code": 0,
                "return_msg": "",
            },
        )

        self.assertEqual(result.status, ResultStatus.SUCCESS)
        self.assertEqual(
            result.data,
            {
                "stock_code": "005930",
                "current_price": 70500,
                "open": 70000,
                "high": 71000,
                "low": 69500,
                "volume": 1234567,
                "turnover": 12345,
                "turnover_unit": "million_krw",
                "as_of_date": "2026-08-20",
                "as_of_time": "15:30:00",
            },
        )

    async def test_normalizes_daily_prices_without_cause_inference(self) -> None:
        request = KiwoomRequest(
            "ka10081",
            {
                "stk_cd": "005930",
                "base_dt": "20260820",
                "upd_stkpc_tp": "1",
            },
            Environment.MOCK,
        )
        result = await self.execute(
            request,
            {
                "stk_cd": "005930",
                "stk_dt_pole_chart_qry": [
                    {
                        "cur_prc": "00070500",
                        "trde_qty": "001234567",
                        "trde_prica": "000012345",
                        "dt": "20260820",
                        "open_pric": "00070000",
                        "high_pric": "00071000",
                        "low_pric": "00069500",
                    }
                ],
                "return_code": 0,
                "return_msg": "",
            },
        )

        self.assertEqual(
            result.data[0],
            {
                "stock_code": "005930",
                "date": "2026-08-20",
                "open": 70000,
                "high": 71000,
                "low": 69500,
                "close": 70500,
                "volume": 1234567,
                "turnover": 12345,
                "turnover_unit": "million_krw",
                "adjusted_price": True,
            },
        )
        self.assertNotIn("cause", result.data[0])
        self.assertNotIn("reason", result.data[0])

    async def test_normalizes_investor_flow_with_signed_values_and_units(self) -> None:
        request = KiwoomRequest(
            "ka10059",
            {
                "dt": "20260820",
                "stk_cd": "005930",
                "amt_qty_tp": "1",
                "trde_tp": "0",
                "unit_tp": "1000",
            },
            Environment.MOCK,
        )
        result = await self.execute(
            request,
            {
                "stk_invsr_orgn": [
                    {
                        "dt": "20260820",
                        "ind_invsr": "-000001234",
                        "frgnr_invsr": "+000000456",
                        "orgn": "+000000778",
                    }
                ],
                "return_code": 0,
                "return_msg": "",
            },
        )

        self.assertEqual(
            result.data[0],
            {
                "stock_code": "005930",
                "date": "2026-08-20",
                "individual": -1234,
                "foreigner": 456,
                "institution": 778,
                "measure": "amount",
                "trade_kind": "net_buy",
                "unit": "million_krw",
                "source_unit": "1000",
            },
        )

    async def test_normalizes_official_stock_list_status_fields(self) -> None:
        request = KiwoomRequest(
            "ka10099", {"mrkt_tp": "0"}, Environment.MOCK
        )
        result = await self.execute(
            request,
            {
                "list": [
                    {
                        "code": "005930",
                        "name": "삼성전자",
                        "listCount": "+000000000123456",
                        "auditInfo": "정상",
                        "regDay": "19750101",
                        "lastPrice": "-0070500",
                        "state": "정상",
                        "marketCode": "0",
                        "marketName": "코스피",
                        "upName": "전기전자",
                        "upSizeName": "대형주",
                        "companyClassName": "",
                        "orderWarning": "0",
                        "nxtEnable": "Y",
                    }
                ],
                "return_code": 0,
                "return_msg": "",
            },
        )

        self.assertEqual(
            result.data[0],
            {
                "code": "005930",
                "name": "삼성전자",
                "listed_shares": 123456,
                "audit_info": "정상",
                "listed_date": "1975-01-01",
                "previous_close": 70500,
                "state": "정상",
                "market_code": "0",
                "market_name": "코스피",
                "industry_name": "전기전자",
                "company_size": "대형주",
                "company_class": "",
                "order_warning": "0",
                "nxt_enabled": True,
            },
        )

    async def test_returns_empty_for_successful_response_without_rows(self) -> None:
        request = KiwoomRequest(
            "ka10081",
            {
                "stk_cd": "005930",
                "base_dt": "20260820",
                "upd_stkpc_tp": "0",
            },
            Environment.MOCK,
        )
        result = await self.execute(
            request,
            {
                "stk_cd": "005930",
                "stk_dt_pole_chart_qry": [],
                "return_code": 0,
                "return_msg": "",
            },
        )

        self.assertEqual(result.status, ResultStatus.EMPTY)
        self.assertEqual(result.data, [])
        self.assertIsNone(result.error)

    async def test_preserves_response_continuation_headers(self) -> None:
        request = KiwoomRequest(
            "ka10099", {"mrkt_tp": "0"}, Environment.MOCK
        )
        result = await self.execute(
            request,
            {"list": [], "return_code": 0, "return_msg": ""},
            headers={
                "api-id": "ka10099",
                "cont-yn": "Y",
                "next-key": "NEXT-1",
            },
        )

        self.assertTrue(result.has_more)
        self.assertEqual(result.next_key, "NEXT-1")
        self.assertEqual(result.raw_reference["api_id"], "ka10099")


class ErrorClassificationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.clock = MutableClock(datetime(2026, 8, 20, 9, 0, tzinfo=SEOUL))
        self.credentials = KiwoomCredentials("APP-SECRET", "KEY-SECRET")
        self.request = KiwoomRequest(
            "ka10007", {"stk_cd": "005930"}, Environment.MOCK
        )

    async def execute(
        self,
        response: FakeHttpResponse | BaseException,
    ):
        http = RecordingHttpClient(token_response(), response)
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)
        result = await adapter.request(self.request)
        return result, http, adapter

    async def test_rate_limit_codes_are_retryable(self) -> None:
        for code in (1700, 1701, 1702):
            with self.subTest(code=code):
                result, _, _ = await self.execute(
                    FakeHttpResponse(
                        {"return_code": code, "return_msg": "호출량 초과"},
                        headers={"Retry-After": "3", "api-id": "ka10007"},
                    )
                )

                self.assertEqual(result.error.category, ErrorCategory.RATE_LIMIT)
                self.assertTrue(result.error.retryable)
                self.assertEqual(result.error.code, code)
                self.assertEqual(
                    result.error.limit_info.provider_message, "호출량 초과"
                )
                self.assertEqual(result.error.limit_info.retry_after_seconds, 3)

    async def test_auth_failure_invalidates_token_without_internal_replay(self) -> None:
        http = RecordingHttpClient(
            token_response("first-token"),
            FakeHttpResponse(
                {
                    "return_code": 8005,
                    "return_msg": "Token이 유효하지 않습니다: first-token",
                }
            ),
            token_response("second-token"),
            FakeHttpResponse(
                {
                    "stk_cd": "005930",
                    "date": "20260820",
                    "tm": "153000",
                    "cur_prc": "70500",
                    "return_code": 0,
                    "return_msg": "",
                }
            ),
        )
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        first = await adapter.request(self.request)

        self.assertEqual(first.error.category, ErrorCategory.AUTH)
        self.assertTrue(first.error.retryable)
        self.assertNotIn("first-token", repr(first))
        self.assertEqual(
            len([call for call in http.calls if not call["url"].endswith("/token")]),
            1,
        )

        second = await adapter.request(self.request)

        self.assertEqual(second.status, ResultStatus.SUCCESS)
        self.assertEqual(
            len([call for call in http.calls if call["url"].endswith("/token")]),
            2,
        )
        self.assertEqual(
            len([call for call in http.calls if not call["url"].endswith("/token")]),
            2,
        )

    async def test_ip_mismatch_is_not_retryable(self) -> None:
        result, _, _ = await self.execute(
            FakeHttpResponse(
                {"return_code": 8010, "return_msg": "발급 IP와 요청 IP 불일치"}
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.IP_MISMATCH)
        self.assertFalse(result.error.retryable)

    async def test_recursive_call_contract_error_is_not_retryable(self) -> None:
        result, _, _ = await self.execute(
            FakeHttpResponse(
                {"return_code": 1687, "return_msg": "재귀 호출 제한"}
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.PROVIDER_CONTRACT)
        self.assertFalse(result.error.retryable)

    async def test_timeout_is_retryable_network_error(self) -> None:
        result, http, _ = await self.execute(
            TimeoutError("APP-SECRET KEY-SECRET test-token")
        )

        self.assertEqual(result.error.category, ErrorCategory.NETWORK)
        self.assertTrue(result.error.retryable)
        self.assertNotIn("APP-SECRET", repr(result))
        self.assertNotIn("KEY-SECRET", repr(result))
        self.assertNotIn("test-token", repr(result))
        self.assertEqual(len(http.calls), 2)

    async def test_http_5xx_is_retryable(self) -> None:
        result, _, _ = await self.execute(
            FakeHttpResponse(
                {"return_msg": "일시적인 서버 오류"},
                status_code=503,
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.HTTP_SERVER)
        self.assertTrue(result.error.retryable)
        self.assertEqual(result.error.http_status, 503)

    async def test_http_4xx_without_provider_code_is_not_retryable(self) -> None:
        result, _, _ = await self.execute(
            FakeHttpResponse(
                {"return_msg": "잘못된 요청"},
                status_code=400,
            )
        )

        self.assertEqual(result.error.category, ErrorCategory.HTTP_CLIENT)
        self.assertFalse(result.error.retryable)
        self.assertEqual(result.error.http_status, 400)

    async def test_token_issue_failure_is_classified_without_secret_leak(self) -> None:
        http = RecordingHttpClient(
            FakeHttpResponse(
                {
                    "return_code": 8001,
                    "return_msg": "검증 실패 APP-SECRET KEY-SECRET",
                }
            )
        )
        adapter = KiwoomAdapter(http, self.credentials, clock=self.clock)

        result = await adapter.authenticate(Environment.MOCK)

        self.assertEqual(result.error.category, ErrorCategory.AUTH)
        self.assertFalse(result.error.retryable)
        self.assertNotIn("APP-SECRET", repr(result))
        self.assertNotIn("KEY-SECRET", repr(result))


if __name__ == "__main__":
    unittest.main()
