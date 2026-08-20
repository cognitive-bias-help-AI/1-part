from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, List, Mapping, Optional, Protocol, Union


REDACTED = "[REDACTED]"

_INLINE_SECRET_PATTERN = re.compile(
    r"(?i)\b("
    r"api[\s_-]*key|"
    r"client[\s_-]*secret|"
    r"secret|"
    r"access[\s_-]*token|"
    r"authorization"
    r")\b(\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|bearer\s+[^\s,;]+|[^\s,;]+)"
)


def _redact_text(value: str) -> str:
    return _INLINE_SECRET_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}{REDACTED}",
        value,
    )


def _is_sensitive_key(key: object) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
    return (
        "authorization" in normalized
        or "apikey" in normalized
        or "secret" in normalized
        or "accesstoken" in normalized
    )


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, Mapping):
        return {
            key: REDACTED if _is_sensitive_key(key) else _redact_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    return value


class AlertEventType(str, Enum):
    AUTH_RECOVERY_FAILED = "AUTH_RECOVERY_FAILED"
    IP_MISMATCH = "IP_MISMATCH"
    PROVIDER_CONTRACT_ERROR = "PROVIDER_CONTRACT_ERROR"


class DeliveryStatus(str, Enum):
    EXCLUDED = "excluded"
    NOT_SENT = "not_sent"
    DELIVERED = "delivered"
    FAILED = "failed"


@dataclass(frozen=True)
class FinalErrorEvent:
    event_type: Union[AlertEventType, str]
    provider: str
    occurred_at: datetime
    execution_id: str
    action_required: str
    retryable: bool
    tr: Optional[str] = None
    error_code: Optional[Union[int, str]] = None
    context: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AlertPayload:
    event_type: AlertEventType
    provider: str
    occurred_at: datetime
    execution_id: str
    action_required: str
    retryable: bool
    tr: Optional[str]
    error_code: Optional[Union[int, str]]
    context: Mapping[str, Any]


class AlertSender(Protocol):
    def __call__(self, alert: AlertPayload) -> object:
        ...


class InMemoryAlertSender:
    """Small test double for standalone verification without external I/O."""

    def __init__(self) -> None:
        self.received: List[AlertPayload] = []

    def __call__(self, alert: AlertPayload) -> None:
        self.received.append(alert)


@dataclass(frozen=True)
class DispatchResult:
    status: DeliveryStatus
    alert: Optional[AlertPayload]
    reason: Optional[str] = None


def handle_final_alert(
    event: FinalErrorEvent,
    sender: Optional[AlertSender] = None,
) -> DispatchResult:
    try:
        event_type = AlertEventType(event.event_type)
    except ValueError:
        return DispatchResult(
            status=DeliveryStatus.EXCLUDED,
            alert=None,
            reason="unsupported_event_type",
        )

    alert = AlertPayload(
        event_type=event_type,
        provider=_redact_text(event.provider),
        occurred_at=event.occurred_at,
        execution_id=_redact_text(event.execution_id),
        action_required=_redact_text(event.action_required),
        retryable=event.retryable,
        tr=_redact_text(event.tr) if event.tr is not None else None,
        error_code=(
            _redact_text(event.error_code)
            if isinstance(event.error_code, str)
            else event.error_code
        ),
        context=_redact_value(event.context),
    )
    if sender is None:
        return DispatchResult(
            status=DeliveryStatus.NOT_SENT,
            alert=alert,
            reason="sender_not_configured",
        )

    try:
        sender(alert)
    except Exception as exc:
        return DispatchResult(
            status=DeliveryStatus.FAILED,
            alert=alert,
            reason=f"sender_error:{type(exc).__name__}",
        )

    return DispatchResult(
        status=DeliveryStatus.DELIVERED,
        alert=alert,
    )
