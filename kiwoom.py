"""키움 REST API를 위한 독립 비동기 Adapter.

이 모듈은 상위 계층이 선택한 TR을 한 번 호출하고 그 결과를 정규화한다.
재시도 반복, 자연어 해석, 종목 Master 검색, 보고서 작성은 담당하지 않는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Mapping, Protocol


class Environment(str, Enum):
    PRODUCTION = "production"
    MOCK = "mock"


class ResultStatus(str, Enum):
    SUCCESS = "success"
    EMPTY = "empty"
    ERROR = "error"


class ErrorCategory(str, Enum):
    INVALID_REQUEST = "invalid_request"
    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    IP_MISMATCH = "ip_mismatch"
    PROVIDER_CONTRACT = "provider_contract"
    NETWORK = "network"
    HTTP_SERVER = "http_server"
    HTTP_CLIENT = "http_client"
    PROVIDER = "provider"


@dataclass(frozen=True)
class KiwoomCredentials:
    app_key: str = field(repr=False)
    secret_key: str = field(repr=False)


@dataclass(frozen=True)
class KiwoomRequest:
    tr: str
    params: Mapping[str, str]
    environment: Environment
    continuation: bool = False
    next_key: str | None = None


@dataclass(frozen=True)
class RateLimitInfo:
    provider_message: str | None = None
    retry_after_seconds: int | None = None


@dataclass(frozen=True)
class ProviderError:
    category: ErrorCategory
    message: str
    retryable: bool
    code: int | str | None = None
    http_status: int | None = None
    limit_info: RateLimitInfo | None = None


@dataclass(frozen=True)
class AdapterResult:
    status: ResultStatus
    provider: str
    tr: str
    request_params: Mapping[str, str]
    data: Mapping[str, Any] | list[Mapping[str, Any]] | None = None
    has_more: bool = False
    next_key: str | None = None
    raw_reference: Mapping[str, Any] = field(default_factory=dict)
    error: ProviderError | None = None


class AsyncHttpResponse(Protocol):
    status_code: int
    headers: Mapping[str, str]

    def json(self) -> Mapping[str, Any]: ...


class AsyncHttpClient(Protocol):
    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        json: Mapping[str, str],
    ) -> AsyncHttpResponse: ...


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now().astimezone()


@dataclass(frozen=True)
class _TrContract:
    path: str
    required: frozenset[str]
    allowed: frozenset[str]


@dataclass(frozen=True)
class _TokenState:
    token: str = field(repr=False)
    expires_at: datetime


_TR_CONTRACTS = {
    "ka10007": _TrContract(
        path="/api/dostk/mrkcond",
        required=frozenset({"stk_cd"}),
        allowed=frozenset({"stk_cd"}),
    ),
    "ka10081": _TrContract(
        path="/api/dostk/chart",
        required=frozenset({"stk_cd", "base_dt", "upd_stkpc_tp"}),
        allowed=frozenset({"stk_cd", "base_dt", "upd_stkpc_tp"}),
    ),
    "ka10059": _TrContract(
        path="/api/dostk/stkinfo",
        required=frozenset(
            {"dt", "stk_cd", "amt_qty_tp", "trde_tp", "unit_tp"}
        ),
        allowed=frozenset(
            {"dt", "stk_cd", "amt_qty_tp", "trde_tp", "unit_tp"}
        ),
    ),
    "ka10099": _TrContract(
        path="/api/dostk/stkinfo",
        required=frozenset({"mrkt_tp"}),
        allowed=frozenset({"mrkt_tp"}),
    ),
}

_BASE_URLS = {
    Environment.PRODUCTION: "https://api.kiwoom.com",
    Environment.MOCK: "https://mockapi.kiwoom.com",
}
_KOREA_TIMEZONE = timezone(timedelta(hours=9))

_RATE_LIMIT_CODES = frozenset({1700, 1701, 1702})
_RETRYABLE_AUTH_CODES = frozenset({8003, 8005, 8103})
_AUTH_CODES = frozenset(
    {
        8001,
        8002,
        8003,
        8005,
        8006,
        8009,
        8011,
        8012,
        8015,
        8016,
        8020,
        8030,
        8031,
        8040,
        8050,
        8103,
    }
)
_PROVIDER_CONTRACT_CODES = frozenset({1501, 1504, 1505, 1687}) | frozenset(
    range(1511, 1518)
)

_STOCK_CODE_PATTERN = re.compile(r"^[0-9]{6}(?:_(?:NX|AL))?$")
_DATE_FIELDS = frozenset({"dt", "base_dt"})
_ENUM_VALUES = {
    "upd_stkpc_tp": frozenset({"0", "1"}),
    "amt_qty_tp": frozenset({"1", "2"}),
    "trde_tp": frozenset({"0", "1", "2"}),
    "unit_tp": frozenset({"1", "1000"}),
    "mrkt_tp": frozenset(
        {"0", "10", "30", "50", "60", "70", "80", "90", "2", "3", "4", "5", "6", "7", "8", "9"}
    ),
}


class KiwoomAdapter:
    """주입된 비동기 HTTP Client를 사용하는 단일 호출 Adapter."""

    def __init__(
        self,
        http_client: AsyncHttpClient,
        credentials: KiwoomCredentials,
        *,
        clock: Clock | None = None,
        refresh_margin: timedelta = timedelta(minutes=1),
        transport_errors: tuple[type[BaseException], ...] = (
            TimeoutError,
            ConnectionError,
            OSError,
        ),
    ) -> None:
        self._http_client = http_client
        self._credentials = credentials
        self._clock = clock or SystemClock()
        self._refresh_margin = refresh_margin
        self._transport_errors = transport_errors
        self._tokens: dict[Environment, _TokenState] = {}

    async def authenticate(self, environment: Environment) -> AdapterResult:
        try:
            response = await self._http_client.post(
                _BASE_URLS[environment] + "/oauth2/token",
                headers={"Content-Type": "application/json;charset=UTF-8"},
                json={
                    "grant_type": "client_credentials",
                    "appkey": self._credentials.app_key,
                    "secretkey": self._credentials.secret_key,
                },
            )
        except self._transport_errors:
            return self._authentication_error_result(
                _network_error("토큰 발급 HTTP 전송 중 오류가 발생했습니다")
            )

        body = dict(response.json())
        response_headers = _lower_headers(response.headers)
        response_error = self._classify_response(
            status_code=response.status_code,
            headers=response_headers,
            body=body,
        )
        if response_error is not None:
            return self._authentication_error_result(
                response_error,
                body=body,
            )

        if not body.get("token") or not body.get("expires_dt"):
            return self._authentication_error_result(
                ProviderError(
                    category=ErrorCategory.PROVIDER_CONTRACT,
                    message="토큰 성공 응답에 token 또는 expires_dt가 없습니다",
                    retryable=False,
                    http_status=response.status_code,
                ),
                body=body,
            )

        token = str(body["token"])
        expires_at = self._parse_token_expiry(str(body["expires_dt"]))
        self._tokens[environment] = _TokenState(token=token, expires_at=expires_at)

        return AdapterResult(
            status=ResultStatus.SUCCESS,
            provider="kiwoom",
            tr="au10001",
            request_params={},
            data={"expires_at": expires_at.isoformat()},
            raw_reference={
                "return_code": body.get("return_code"),
                "return_msg": self._sanitize_message(body.get("return_msg")),
            },
        )

    async def request(self, request: KiwoomRequest) -> AdapterResult:
        validation_error = self._validate_request(request)
        if validation_error is not None:
            return self._error_result(request, validation_error)

        token_state = self._tokens.get(request.environment)
        if token_state is None or self._token_needs_refresh(token_state):
            authentication = await self.authenticate(request.environment)
            if authentication.status is ResultStatus.ERROR:
                return AdapterResult(
                    status=ResultStatus.ERROR,
                    provider="kiwoom",
                    tr=request.tr,
                    request_params=dict(request.params),
                    error=authentication.error,
                    raw_reference=authentication.raw_reference,
                )
            token_state = self._tokens[request.environment]

        headers = {
            "Content-Type": "application/json;charset=UTF-8",
            "authorization": f"Bearer {token_state.token}",
            "api-id": request.tr,
        }
        if request.continuation:
            headers["cont-yn"] = "Y"
            headers["next-key"] = request.next_key or ""

        contract = _TR_CONTRACTS[request.tr]
        try:
            response = await self._http_client.post(
                _BASE_URLS[request.environment] + contract.path,
                headers=headers,
                json=dict(request.params),
            )
        except self._transport_errors:
            return self._error_result(
                request,
                _network_error("Provider HTTP 전송 중 오류가 발생했습니다"),
            )

        body = dict(response.json())
        response_headers = _lower_headers(response.headers)
        response_error = self._classify_response(
            status_code=response.status_code,
            headers=response_headers,
            body=body,
        )
        if response_error is not None:
            if (
                response_error.category is ErrorCategory.AUTH
                and response_error.retryable
            ):
                self._tokens.pop(request.environment, None)
            return AdapterResult(
                status=ResultStatus.ERROR,
                provider="kiwoom",
                tr=request.tr,
                request_params=dict(request.params),
                error=response_error,
                raw_reference={
                    "api_id": response_headers.get("api-id"),
                    "return_code": body.get("return_code"),
                    "return_msg": response_error.message,
                },
            )

        has_more = response_headers.get("cont-yn", "").upper() == "Y"
        next_key = response_headers.get("next-key") if has_more else None
        normalized_data = self._normalize_data(request, body)

        return AdapterResult(
            status=(
                ResultStatus.EMPTY
                if normalized_data == [] or normalized_data == {}
                else ResultStatus.SUCCESS
            ),
            provider="kiwoom",
            tr=request.tr,
            request_params=dict(request.params),
            data=normalized_data,
            has_more=has_more,
            next_key=next_key,
            raw_reference={
                "api_id": response_headers.get("api-id"),
                "return_code": body.get("return_code"),
                "return_msg": self._sanitize_message(body.get("return_msg")),
            },
        )

    def _parse_token_expiry(self, value: str) -> datetime:
        return datetime.strptime(value, "%Y%m%d%H%M%S").replace(
            tzinfo=_KOREA_TIMEZONE
        )

    def _token_needs_refresh(self, state: _TokenState) -> bool:
        return self._clock.now() + self._refresh_margin >= state.expires_at

    def _authentication_error_result(
        self,
        error: ProviderError,
        *,
        body: Mapping[str, Any] | None = None,
    ) -> AdapterResult:
        payload = body or {}
        return AdapterResult(
            status=ResultStatus.ERROR,
            provider="kiwoom",
            tr="au10001",
            request_params={},
            error=error,
            raw_reference={
                "return_code": payload.get("return_code"),
                "return_msg": self._sanitize_message(payload.get("return_msg")),
            },
        )

    def _classify_response(
        self,
        *,
        status_code: int,
        headers: Mapping[str, str],
        body: Mapping[str, Any],
    ) -> ProviderError | None:
        code = _normalized_code(body.get("return_code"))
        message = self._sanitize_message(body.get("return_msg"))

        if code in _RATE_LIMIT_CODES:
            return ProviderError(
                category=ErrorCategory.RATE_LIMIT,
                message=message or "Provider 호출 제한에 도달했습니다",
                retryable=True,
                code=code,
                http_status=status_code,
                limit_info=RateLimitInfo(
                    provider_message=message,
                    retry_after_seconds=_retry_after_seconds(headers),
                ),
            )
        if code == 8010:
            return ProviderError(
                category=ErrorCategory.IP_MISMATCH,
                message=message or "토큰 발급 IP와 요청 IP가 다릅니다",
                retryable=False,
                code=code,
                http_status=status_code,
            )
        if code in _AUTH_CODES:
            return ProviderError(
                category=ErrorCategory.AUTH,
                message=message or "Provider 인증에 실패했습니다",
                retryable=code in _RETRYABLE_AUTH_CODES,
                code=code,
                http_status=status_code,
            )
        if code in _PROVIDER_CONTRACT_CODES:
            return ProviderError(
                category=ErrorCategory.PROVIDER_CONTRACT,
                message=message or "Provider 호출 계약 오류입니다",
                retryable=False,
                code=code,
                http_status=status_code,
            )
        if status_code >= 500:
            return ProviderError(
                category=ErrorCategory.HTTP_SERVER,
                message=message or "Provider 서버 오류입니다",
                retryable=True,
                code=code,
                http_status=status_code,
            )
        if status_code >= 400:
            return ProviderError(
                category=ErrorCategory.HTTP_CLIENT,
                message=message or "Provider HTTP 요청 오류입니다",
                retryable=False,
                code=code,
                http_status=status_code,
            )
        if code not in (None, 0):
            return ProviderError(
                category=ErrorCategory.PROVIDER,
                message=message or "Provider가 오류를 반환했습니다",
                retryable=False,
                code=code,
                http_status=status_code,
            )
        return None

    def _sanitize_message(self, value: Any) -> str:
        if value in (None, ""):
            return ""
        message = str(value)
        secrets = [self._credentials.app_key, self._credentials.secret_key]
        secrets.extend(state.token for state in self._tokens.values())
        for secret in secrets:
            if secret:
                message = message.replace(secret, "[REDACTED]")
        return message

    @staticmethod
    def _normalize_data(
        request: KiwoomRequest,
        body: Mapping[str, Any],
    ) -> Mapping[str, Any] | list[Mapping[str, Any]]:
        if request.tr == "ka10007":
            return _normalize_current_quote(body)
        if request.tr == "ka10081":
            return _normalize_daily_prices(request, body)
        if request.tr == "ka10059":
            return _normalize_investor_flow(request, body)
        if request.tr == "ka10099":
            return _normalize_stock_list(body)
        return {}

    @staticmethod
    def _validate_request(request: KiwoomRequest) -> ProviderError | None:
        if not isinstance(request.environment, Environment):
            return _invalid_request(
                "environment는 Environment.PRODUCTION 또는 Environment.MOCK이어야 합니다"
            )

        contract = _TR_CONTRACTS.get(request.tr)
        if contract is None:
            return _invalid_request(f"지원하지 않는 TR입니다: {request.tr}")

        supplied = set(request.params)
        missing = sorted(contract.required - supplied)
        if missing:
            return _invalid_request(
                "필수 요청 파라미터가 없습니다: " + ", ".join(missing)
            )

        unknown = sorted(supplied - contract.allowed)
        if unknown:
            return _invalid_request(
                "공식 계약에 없는 요청 파라미터입니다: " + ", ".join(unknown)
            )

        stock_code = request.params.get("stk_cd")
        if stock_code is not None and not _STOCK_CODE_PATTERN.fullmatch(stock_code):
            return _invalid_request(f"stk_cd 형식이 올바르지 않습니다: {stock_code}")

        for field_name in _DATE_FIELDS & supplied:
            value = request.params[field_name]
            try:
                datetime.strptime(value, "%Y%m%d")
            except ValueError:
                return _invalid_request(
                    f"{field_name}은 실제 YYYYMMDD 날짜여야 합니다: {value}"
                )

        for field_name, allowed_values in _ENUM_VALUES.items():
            value = request.params.get(field_name)
            if value is not None and value not in allowed_values:
                return _invalid_request(
                    f"{field_name} 값이 공식 허용 목록에 없습니다: {value}"
                )

        if request.continuation and not request.next_key:
            return _invalid_request("continuation=True이면 next_key가 필요합니다")
        if request.next_key and not request.continuation:
            return _invalid_request("next_key가 있으면 continuation=True여야 합니다")

        return None

    @staticmethod
    def _error_result(
        request: KiwoomRequest,
        error: ProviderError,
    ) -> AdapterResult:
        return AdapterResult(
            status=ResultStatus.ERROR,
            provider="kiwoom",
            tr=request.tr,
            request_params=dict(request.params),
            error=error,
        )


def _invalid_request(message: str) -> ProviderError:
    return ProviderError(
        category=ErrorCategory.INVALID_REQUEST,
        message=message,
        retryable=False,
    )


def _network_error(message: str) -> ProviderError:
    return ProviderError(
        category=ErrorCategory.NETWORK,
        message=message,
        retryable=True,
    )


def _normalized_code(value: Any) -> int | str | None:
    if value is None or value == "":
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return text


def _lower_headers(headers: Mapping[str, Any]) -> dict[str, str]:
    return {str(key).lower(): str(value) for key, value in headers.items()}


def _retry_after_seconds(headers: Mapping[str, str]) -> int | None:
    value = headers.get("retry-after")
    if value is None or not value.isdigit():
        return None
    return int(value)


def _normalize_current_quote(body: Mapping[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    _copy_value(data, "stock_code", body, "stk_cd")
    _copy_integer(data, "current_price", body, "cur_prc", absolute=True)
    _copy_integer(data, "open", body, "open_pric", absolute=True)
    _copy_integer(data, "high", body, "high_pric", absolute=True)
    _copy_integer(data, "low", body, "low_pric", absolute=True)
    _copy_integer(data, "volume", body, "trde_qty", absolute=True)
    if _copy_integer(data, "turnover", body, "trde_prica", absolute=True):
        data["turnover_unit"] = "million_krw"
    if body.get("date") not in (None, ""):
        data["as_of_date"] = _date_string(body["date"])
    if body.get("tm") not in (None, ""):
        data["as_of_time"] = _time_string(body["tm"])
    return data


def _normalize_daily_prices(
    request: KiwoomRequest,
    body: Mapping[str, Any],
) -> list[dict[str, Any]]:
    stock_code = body.get("stk_cd") or request.params["stk_cd"]
    adjusted_price = request.params["upd_stkpc_tp"] == "1"
    normalized: list[dict[str, Any]] = []
    for raw_row in body.get("stk_dt_pole_chart_qry") or []:
        row = dict(raw_row)
        item: dict[str, Any] = {
            "stock_code": stock_code,
            "adjusted_price": adjusted_price,
        }
        if row.get("dt") not in (None, ""):
            item["date"] = _date_string(row["dt"])
        _copy_integer(item, "open", row, "open_pric", absolute=True)
        _copy_integer(item, "high", row, "high_pric", absolute=True)
        _copy_integer(item, "low", row, "low_pric", absolute=True)
        _copy_integer(item, "close", row, "cur_prc", absolute=True)
        _copy_integer(item, "volume", row, "trde_qty", absolute=True)
        if _copy_integer(item, "turnover", row, "trde_prica", absolute=True):
            item["turnover_unit"] = "million_krw"
        normalized.append(item)
    return normalized


def _normalize_investor_flow(
    request: KiwoomRequest,
    body: Mapping[str, Any],
) -> list[dict[str, Any]]:
    measure = "amount" if request.params["amt_qty_tp"] == "1" else "quantity"
    trade_kind = {"0": "net_buy", "1": "buy", "2": "sell"}[
        request.params["trde_tp"]
    ]
    if measure == "amount":
        unit = "million_krw"
    elif request.params["unit_tp"] == "1000":
        unit = "thousand_shares"
    else:
        unit = "shares"

    normalized: list[dict[str, Any]] = []
    for raw_row in body.get("stk_invsr_orgn") or []:
        row = dict(raw_row)
        item: dict[str, Any] = {
            "stock_code": request.params["stk_cd"],
            "measure": measure,
            "trade_kind": trade_kind,
            "unit": unit,
            "source_unit": request.params["unit_tp"],
        }
        if row.get("dt") not in (None, ""):
            item["date"] = _date_string(row["dt"])
        _copy_integer(item, "individual", row, "ind_invsr")
        _copy_integer(item, "foreigner", row, "frgnr_invsr")
        _copy_integer(item, "institution", row, "orgn")
        normalized.append(item)
    return normalized


def _normalize_stock_list(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    field_names = {
        "code": "code",
        "name": "name",
        "audit_info": "auditInfo",
        "state": "state",
        "market_code": "marketCode",
        "market_name": "marketName",
        "industry_name": "upName",
        "company_size": "upSizeName",
        "company_class": "companyClassName",
        "order_warning": "orderWarning",
    }
    for raw_row in body.get("list") or []:
        row = dict(raw_row)
        item: dict[str, Any] = {}
        for target, source in field_names.items():
            _copy_value(item, target, row, source)
        _copy_integer(item, "listed_shares", row, "listCount", absolute=True)
        _copy_integer(item, "previous_close", row, "lastPrice", absolute=True)
        if row.get("regDay") not in (None, ""):
            item["listed_date"] = _date_string(row["regDay"])
        if row.get("nxtEnable") not in (None, ""):
            item["nxt_enabled"] = str(row["nxtEnable"]).upper() == "Y"
        normalized.append(item)
    return normalized


def _copy_value(
    target: dict[str, Any],
    target_name: str,
    source: Mapping[str, Any],
    source_name: str,
) -> bool:
    if source_name not in source or source[source_name] is None:
        return False
    target[target_name] = source[source_name]
    return True


def _copy_integer(
    target: dict[str, Any],
    target_name: str,
    source: Mapping[str, Any],
    source_name: str,
    *,
    absolute: bool = False,
) -> bool:
    value = source.get(source_name)
    if value in (None, ""):
        return False
    number = int(str(value).replace(",", ""))
    target[target_name] = abs(number) if absolute else number
    return True


def _date_string(value: Any) -> str:
    return datetime.strptime(str(value), "%Y%m%d").date().isoformat()


def _time_string(value: Any) -> str:
    return datetime.strptime(str(value), "%H%M%S").time().isoformat()
