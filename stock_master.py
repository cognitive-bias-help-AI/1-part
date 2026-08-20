"""외부에서 주입된 공식 종목 Master를 검색하는 독립 모듈."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Collection, FrozenSet, Iterable, Mapping, Optional, Tuple


class StockMasterError(Exception):
    """종목 Master 구성 또는 로드 오류의 기반 형식."""


class StockMasterDataError(StockMasterError, ValueError):
    """Master 또는 별칭 데이터가 계약을 위반한 경우."""


class StockMasterLoadError(StockMasterError):
    """외부 loader가 Master를 읽지 못한 경우."""


class MatchType(str, Enum):
    """검색어와 종목이 일치한 방식."""

    EXACT_CODE = "exact_code"
    EXACT_NAME = "exact_name"
    EXACT_ALIAS = "exact_alias"
    NAME_PREFIX = "name_prefix"
    INITIALS = "initials"


class ResultKind(str, Enum):
    """검색 결과의 형태."""

    RESOLVED = "resolved"
    CANDIDATES = "candidates"
    EMPTY = "empty"


class EmptyReason(str, Enum):
    """정상적인 빈 검색 결과의 사유."""

    EMPTY_QUERY = "empty_query"
    NOT_FOUND = "not_found"
    INVALID_ALIAS_TARGET = "invalid_alias_target"


@dataclass(frozen=True)
class StockRecord:
    """공식 Master에서 주입받는 종목 레코드."""

    code: str
    name: str
    market: str
    management_status: Optional[str] = None
    trading_status: Optional[str] = None


@dataclass(frozen=True)
class SearchCandidate:
    """일치 근거와 우선순위를 포함한 종목 후보."""

    stock: StockRecord
    match_type: MatchType
    priority: int


@dataclass(frozen=True)
class SearchResult:
    """단일 확정, 후보 목록, 빈 결과 중 하나를 표현한다."""

    kind: ResultKind
    resolved: Optional[SearchCandidate] = None
    candidates: Tuple[SearchCandidate, ...] = ()
    reason: Optional[EmptyReason] = None
    truncated: bool = False


@dataclass(frozen=True)
class InvalidAlias:
    """공식 Master에 없는 코드를 가리키는 별칭."""

    alias: str
    target_code: str


_MATCH_PRIORITY = {
    MatchType.EXACT_CODE: 1,
    MatchType.EXACT_NAME: 2,
    MatchType.EXACT_ALIAS: 3,
    MatchType.NAME_PREFIX: 4,
    MatchType.INITIALS: 5,
}

_CHOSEONG = (
    "ㄱ",
    "ㄲ",
    "ㄴ",
    "ㄷ",
    "ㄸ",
    "ㄹ",
    "ㅁ",
    "ㅂ",
    "ㅃ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅉ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
)
_CHOSEONG_SET = frozenset(_CHOSEONG)


def _normalize_text(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def _prefixes(value: str) -> Tuple[str, ...]:
    return tuple(value[:length] for length in range(1, len(value) + 1))


def _hangul_initials(value: str) -> str:
    initials = []
    for character in _normalize_text(value):
        code_point = ord(character)
        if 0xAC00 <= code_point <= 0xD7A3:
            initials.append(_CHOSEONG[(code_point - 0xAC00) // 588])
        elif character != " ":
            initials.append(character)
    return "".join(initials)


def _is_initials_query(value: str) -> bool:
    characters = value.replace(" ", "")
    return bool(characters) and all(character in _CHOSEONG_SET for character in characters)


class StockMaster:
    """주입된 Master로 검색 인덱스를 한 번 구축한다."""

    def __init__(
        self,
        records: Iterable[StockRecord],
        aliases: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._records = tuple(records)
        self._code_index = {}
        self._name_index = {}
        self._prefix_index = {}
        self._initials_index = {}

        for stock in self._records:
            self._validate_record(stock)
            normalized_name = _normalize_text(stock.name)
            normalized_code = _normalize_text(stock.code)
            if normalized_code in self._code_index:
                raise StockMasterDataError(
                    "duplicate stock code after normalization: {!r}".format(stock.code)
                )
            self._code_index[normalized_code] = stock
            self._name_index.setdefault(normalized_name, []).append(stock)
            for prefix in _prefixes(normalized_name):
                self._prefix_index.setdefault(prefix, []).append(stock)
            for initials_prefix in _prefixes(_hangul_initials(normalized_name)):
                self._initials_index.setdefault(initials_prefix, []).append(stock)

        self._alias_index = {}
        self._invalid_alias_keys = set()
        invalid_aliases = []
        seen_alias_targets = {}
        for alias, target_code in (aliases or {}).items():
            normalized_alias = self._validate_required_text("alias", alias)
            normalized_target = self._validate_required_text(
                "alias target code", target_code
            )
            previous_target = seen_alias_targets.get(normalized_alias)
            if previous_target is not None and previous_target != normalized_target:
                raise StockMasterDataError(
                    "conflicting targets for normalized alias: {!r}".format(alias)
                )
            seen_alias_targets[normalized_alias] = normalized_target

            stock = self._code_index.get(normalized_target)
            if stock is not None:
                self._alias_index[normalized_alias] = stock
            else:
                self._invalid_alias_keys.add(normalized_alias)
                invalid_aliases.append(
                    InvalidAlias(alias=alias, target_code=target_code)
                )
        self.invalid_aliases = tuple(invalid_aliases)

    @classmethod
    def from_loader(
        cls,
        loader: Callable[[], Iterable[StockRecord]],
        aliases: Optional[Mapping[str, str]] = None,
    ) -> "StockMaster":
        """외부 loader의 읽기 실패를 데이터 검증 오류와 구분한다."""

        try:
            records = tuple(loader())
        except Exception as exc:
            raise StockMasterLoadError("failed to load stock master") from exc
        return cls(records, aliases=aliases)

    def search(
        self,
        query: str,
        *,
        limit: int,
        include_markets: Optional[Collection[str]] = None,
        exclude_markets: Optional[Collection[str]] = None,
    ) -> SearchResult:
        """검색어를 단일 종목, 후보 목록 또는 빈 결과로 연결한다."""

        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer")

        normalized_query = _normalize_text(query)
        if not normalized_query:
            return SearchResult(kind=ResultKind.EMPTY, reason=EmptyReason.EMPTY_QUERY)

        included_markets = self._normalize_markets(include_markets)
        excluded_markets = self._normalize_markets(exclude_markets)

        stock = self._code_index.get(normalized_query)
        if stock is not None and self._market_allowed(
            stock, included_markets, excluded_markets
        ):
            return self._resolved(stock, MatchType.EXACT_CODE)

        exact_names = tuple(
            item
            for item in self._name_index.get(normalized_query, ())
            if self._market_allowed(item, included_markets, excluded_markets)
        )
        if len(exact_names) == 1:
            return self._resolved(exact_names[0], MatchType.EXACT_NAME)
        if len(exact_names) > 1:
            candidates = tuple(
                SearchCandidate(stock=item, match_type=MatchType.EXACT_NAME, priority=2)
                for item in sorted(exact_names, key=lambda item: (_normalize_text(item.name), item.code))[
                    :limit
                ]
            )
            return SearchResult(
                kind=ResultKind.CANDIDATES,
                candidates=candidates,
                truncated=len(exact_names) > limit,
            )

        stock = self._alias_index.get(normalized_query)
        if stock is not None and self._market_allowed(
            stock, included_markets, excluded_markets
        ):
            return self._resolved(stock, MatchType.EXACT_ALIAS)

        candidates = [
            SearchCandidate(
                stock=item,
                match_type=MatchType.NAME_PREFIX,
                priority=_MATCH_PRIORITY[MatchType.NAME_PREFIX],
            )
            for item in self._prefix_index.get(normalized_query, ())
            if self._market_allowed(item, included_markets, excluded_markets)
        ]
        if _is_initials_query(normalized_query):
            initials_query = normalized_query.replace(" ", "")
            candidates.extend(
                SearchCandidate(
                    stock=item,
                    match_type=MatchType.INITIALS,
                    priority=_MATCH_PRIORITY[MatchType.INITIALS],
                )
                for item in self._initials_index.get(initials_query, ())
                if self._market_allowed(item, included_markets, excluded_markets)
            )

        ordered_candidates = self._deduplicate_and_sort(candidates)
        if ordered_candidates:
            return SearchResult(
                kind=ResultKind.CANDIDATES,
                candidates=ordered_candidates[:limit],
                truncated=len(ordered_candidates) > limit,
            )

        if normalized_query in self._invalid_alias_keys:
            return SearchResult(
                kind=ResultKind.EMPTY,
                reason=EmptyReason.INVALID_ALIAS_TARGET,
            )

        return SearchResult(kind=ResultKind.EMPTY, reason=EmptyReason.NOT_FOUND)

    @classmethod
    def _validate_record(cls, stock: StockRecord) -> None:
        if not isinstance(stock, StockRecord):
            raise StockMasterDataError("records must contain StockRecord instances")
        cls._validate_required_text("stock code", stock.code)
        cls._validate_required_text("stock name", stock.name)
        cls._validate_required_text("market", stock.market)

    @staticmethod
    def _validate_required_text(field_name: str, value: str) -> str:
        if not isinstance(value, str):
            raise StockMasterDataError("{} must be a string".format(field_name))
        normalized = _normalize_text(value)
        if not normalized:
            raise StockMasterDataError("{} must not be empty".format(field_name))
        return normalized

    @staticmethod
    def _normalize_markets(
        markets: Optional[Collection[str]],
    ) -> Optional[FrozenSet[str]]:
        if markets is None:
            return None
        return frozenset(_normalize_text(market) for market in markets)

    @staticmethod
    def _market_allowed(
        stock: StockRecord,
        included_markets: Optional[FrozenSet[str]],
        excluded_markets: Optional[FrozenSet[str]],
    ) -> bool:
        market = _normalize_text(stock.market)
        if included_markets is not None and market not in included_markets:
            return False
        return excluded_markets is None or market not in excluded_markets

    @staticmethod
    def _deduplicate_and_sort(
        candidates: Iterable[SearchCandidate],
    ) -> Tuple[SearchCandidate, ...]:
        best_by_code = {}
        for candidate in candidates:
            code = _normalize_text(candidate.stock.code)
            current = best_by_code.get(code)
            if current is None or candidate.priority < current.priority:
                best_by_code[code] = candidate

        return tuple(
            sorted(
                best_by_code.values(),
                key=lambda item: (
                    item.priority,
                    _normalize_text(item.stock.name),
                    item.stock.code,
                ),
            )
        )

    @staticmethod
    def _resolved(stock: StockRecord, match_type: MatchType) -> SearchResult:
        return SearchResult(
            kind=ResultKind.RESOLVED,
            resolved=SearchCandidate(
                stock=stock,
                match_type=match_type,
                priority=_MATCH_PRIORITY[match_type],
            ),
        )
