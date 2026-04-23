# utils/sms_alert.py
"""
SMS Alert Module — sends threat notifications via Twilio.
Supports multiple recipient phone numbers and a global cooldown
to prevent spam (same as email alerts).

Setup:
    1. Sign up at https://www.twilio.com (free trial available)
    2. Get your Account SID, Auth Token, and a Twilio phone number
    3. Add them to your .env file (see below)
"""
import os
import time
import threading
from dotenv import load_dotenv

from utils.logger import get_logger

logger = get_logger("sms_alert")

# Minimum seconds between consecutive SMS alerts (global cooldown)
SMS_COOLDOWN_SECONDS = 60


class SMSSender:
    def __init__(self):
        # Load environment variables from .env file
        load_dotenv()
        self.account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        self.auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        self.from_number = os.getenv("TWILIO_PHONE_NUMBER")

        # Support multiple recipients — comma-separated in .env
        raw_recipients = os.getenv("SMS_RECIPIENT_NUMBERS", "")
        self.recipient_numbers = [
            n.strip() for n in raw_recipients.split(",") if n.strip()
        ]

        self.configured = False
        self.client = None

        if self.account_sid and self.auth_token and self.from_number and self.recipient_numbers:
            try:
                from twilio.rest import Client
                self.client = Client(self.account_sid, self.auth_token)
                self.configured = True
                logger.info(
                    "SMS alerts configured for %d recipient(s).",
                    len(self.recipient_numbers),
                )
            except Exception as e:
                logger.warning("Failed to initialize Twilio client: %s", e)
        else:
            logger.info(
                "SMS alerts not configured (missing TWILIO_ACCOUNT_SID, "
                "TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER, or SMS_RECIPIENT_NUMBERS in .env)."
            )

        # Global cooldown state — shared across all threat types
        self._last_send_time: float = 0.0
        self._lock = threading.Lock()

    def send_alert_async(self, threat_type: str, confidence: float,
                         police_contact: dict | None = None,
                         fire_department: dict | None = None):
        """Queue an SMS alert in a background thread (non-blocking)."""
        if not self.configured:
            return

        # ── Cooldown check (thread-safe) ──────────────────────────────────
        with self._lock:
            now = time.time()
            elapsed = now - self._last_send_time
            if elapsed < SMS_COOLDOWN_SECONDS:
                remaining = SMS_COOLDOWN_SECONDS - elapsed
                logger.info(
                    "SMS cooldown active — skipping %s alert (%.0fs remaining).",
                    threat_type, remaining,
                )
                return
            self._last_send_time = now

        t = threading.Thread(
            target=self._send_sms,
            args=(threat_type, confidence, police_contact, fire_department),
            daemon=True,
        )
        t.start()

    def _send_sms(self, threat_type: str, confidence: float,
                  police_contact: dict | None = None,
                  fire_department: dict | None = None):
        """Send SMS to all configured recipients."""
        try:
            # Build message body
            body = (
                f"🚨 SECURITY ALERT 🚨\n"
                f"Threat: {threat_type}\n"
                f"Confidence: {confidence:.1%}\n"
            )

            # Add emergency contact based on threat type
            if threat_type in ("FIRE", "SMOKE") and fire_department:
                body += (
                    f"\n🔥 FIRE DEPT:\n"
                    f"  {fire_department.get('station_name', 'N/A')}\n"
                    f"  Phone: {fire_department.get('phone', 'N/A')}\n"
                    f"  Emergency: {fire_department.get('emergency', '101')}\n"
                )
            elif threat_type == "PISTOL" and police_contact:
                body += (
                    f"\n🚔 POLICE:\n"
                    f"  {police_contact.get('station_name', 'N/A')}\n"
                    f"  Phone: {police_contact.get('phone', 'N/A')}\n"
                    f"  Emergency: {police_contact.get('emergency', '112')}\n"
                )

            body += "\nTake immediate action!"

            # Send to each recipient
            for number in self.recipient_numbers:
                try:
                    message = self.client.messages.create(
                        body=body,
                        from_=self.from_number,
                        to=number,
                    )
                    logger.info(
                        "SMS sent to %s for %s (SID: %s)",
                        number, threat_type, message.sid,
                    )
                except Exception as e:
                    logger.error("Failed to send SMS to %s: %s", number, e)

        except Exception as e:
            # On failure, reset cooldown so next attempt isn't blocked
            with self._lock:
                self._last_send_time = 0.0
            logger.error("SMS alert failed: %s", e)
