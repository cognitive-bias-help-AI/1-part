from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("alerts.py")


def load_alerts_module():
    """Load the sibling module without depending on package layout."""
    if not MODULE_PATH.exists():
        raise AssertionError("alerts.py must exist")

    spec = importlib.util.spec_from_file_location("standalone_alerts", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("alerts.py must be importable")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class AlertsTest(unittest.TestCase):
    def test_allowed_event_types_create_alert_payloads(self):
        alerts = load_alerts_module()
        occurred_at = datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
        allowed_types = (
            "AUTH_RECOVERY_FAILED",
            "IP_MISMATCH",
            "PROVIDER_CONTRACT_ERROR",
        )

        for event_type in allowed_types:
            with self.subTest(event_type=event_type):
                event = alerts.FinalErrorEvent(
                    event_type=event_type,
                    provider="kiwoom",
                    occurred_at=occurred_at,
                    execution_id="run-001",
                    action_required="설정과 호출 계약을 확인하세요.",
                    retryable=False,
                )

                result = alerts.handle_final_alert(event)

                self.assertEqual(result.status, alerts.DeliveryStatus.NOT_SENT)
                self.assertIsNotNone(result.alert)
                self.assertEqual(result.alert.event_type.value, event_type)
                self.assertEqual(result.alert.provider, "kiwoom")
                self.assertEqual(result.alert.occurred_at, occurred_at)
                self.assertEqual(result.reason, "sender_not_configured")

    def test_disallowed_event_is_excluded_without_an_alert(self):
        alerts = load_alerts_module()
        sender = alerts.InMemoryAlertSender()
        event = alerts.FinalErrorEvent(
            event_type="TEMPORARY_RATE_LIMIT",
            provider="kiwoom",
            occurred_at=datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc),
            execution_id="run-002",
            action_required="재시도 가능한 일시 오류입니다.",
            retryable=True,
        )

        try:
            result = alerts.handle_final_alert(event, sender=sender)
        except Exception as exc:  # A disallowed event must be an explicit result.
            self.fail(
                "disallowed events must not raise; "
                f"received {type(exc).__name__}"
            )

        self.assertEqual(result.status, alerts.DeliveryStatus.EXCLUDED)
        self.assertIsNone(result.alert)
        self.assertEqual(result.reason, "unsupported_event_type")
        self.assertEqual(sender.received, [])

    def test_sensitive_values_are_redacted_from_message_and_context(self):
        alerts = load_alerts_module()
        event = alerts.FinalErrorEvent(
            event_type="AUTH_RECOVERY_FAILED",
            provider="kiwoom",
            occurred_at=datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc),
            execution_id="run-003",
            action_required=(
                "API Key=api-123, Secret: sec-456, "
                "Access Token: tok-789, Authorization: Bearer bearer-000"
            ),
            retryable=False,
            context={
                "api_key": "context-api-123",
                "api_key_value": "context-api-value-321",
                "client_secret": "context-secret-456",
                "secret_key": "context-secret-key-654",
                "access_token": "context-token-789",
                "Authorization": "Bearer context-bearer-000",
                "authorization_header": "Bearer context-header-111",
                "nested": {"message": "secret=inner-secret-999"},
                "safe": "TR 호출 설정을 확인하세요.",
            },
        )

        result = alerts.handle_final_alert(event)

        serialized = json.dumps(
            asdict(result.alert), ensure_ascii=False, default=str
        )
        for secret in (
            "api-123",
            "sec-456",
            "tok-789",
            "bearer-000",
            "context-api-123",
            "context-api-value-321",
            "context-secret-456",
            "context-secret-key-654",
            "context-token-789",
            "context-bearer-000",
            "context-header-111",
            "inner-secret-999",
        ):
            with self.subTest(secret=secret):
                self.assertNotIn(secret, serialized)
        self.assertIn("[REDACTED]", serialized)
        self.assertIn("TR 호출 설정을 확인하세요.", serialized)

    def test_execution_id_tr_and_error_code_are_preserved(self):
        alerts = load_alerts_module()
        event = alerts.FinalErrorEvent(
            event_type="PROVIDER_CONTRACT_ERROR",
            provider="kiwoom",
            occurred_at=datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc),
            execution_id="run-contract-1687",
            action_required="요청 주소, 헤더, 본문, 파라미터를 확인하세요.",
            retryable=False,
            tr="ka10001",
            error_code=1687,
        )

        result = alerts.handle_final_alert(event)

        self.assertIsNotNone(result.alert)
        self.assertEqual(result.alert.execution_id, "run-contract-1687")
        self.assertEqual(result.alert.tr, "ka10001")
        self.assertEqual(result.alert.error_code, 1687)

    def test_in_memory_sender_receives_the_alert_once(self):
        alerts = load_alerts_module()
        sender_class = getattr(alerts, "InMemoryAlertSender", None)
        self.assertIsNotNone(sender_class, "an in-memory sender must be provided")
        sender = sender_class()
        event = alerts.FinalErrorEvent(
            event_type="IP_MISMATCH",
            provider="kiwoom",
            occurred_at=datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc),
            execution_id="run-004",
            action_required="등록 IP와 호출 IP를 확인하세요.",
            retryable=False,
        )

        result = alerts.handle_final_alert(event, sender=sender)

        self.assertEqual(result.status, alerts.DeliveryStatus.DELIVERED)
        self.assertEqual(len(sender.received), 1)
        self.assertEqual(sender.received[0], result.alert)

    def test_sender_failure_is_not_retried_or_exposed(self):
        alerts = load_alerts_module()

        class FailingSender:
            def __init__(self):
                self.calls = 0

            def __call__(self, alert):
                self.calls += 1
                raise RuntimeError("Access Token: sender-secret-123")

        sender = FailingSender()
        event = alerts.FinalErrorEvent(
            event_type="IP_MISMATCH",
            provider="kiwoom",
            occurred_at=datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc),
            execution_id="run-005",
            action_required="등록 IP와 호출 IP를 확인하세요.",
            retryable=False,
        )

        try:
            result = alerts.handle_final_alert(event, sender=sender)
        except Exception as exc:
            self.fail(
                "sender failures must be returned safely; "
                f"received {type(exc).__name__}"
            )

        self.assertEqual(sender.calls, 1)
        self.assertEqual(result.status, alerts.DeliveryStatus.FAILED)
        self.assertEqual(result.reason, "sender_error:RuntimeError")
        self.assertNotIn("sender-secret-123", repr(result))


if __name__ == "__main__":
    unittest.main()
