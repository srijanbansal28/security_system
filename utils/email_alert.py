# utils/email_alert.py
import os
import smtplib
import time
import threading
from email.message import EmailMessage
from email.utils import make_msgid
from dotenv import load_dotenv

from utils.logger import get_logger

logger = get_logger("email_alert")

# Minimum seconds between consecutive email alerts (global cooldown)
EMAIL_COOLDOWN_SECONDS = 60


class EmailSender:
    def __init__(self):
        # Load environment variables from .env file
        load_dotenv()
        self.sender_email = os.getenv("SENDER_EMAIL")
        self.password = os.getenv("EMAIL_PASSWORD")
        # Support multiple recipients — comma-separated in .env
        raw_recipients = os.getenv("RECIPIENT_EMAIL", "")
        self.recipient_emails = [
            e.strip() for e in raw_recipients.split(",") if e.strip()
        ]

        self.configured = False
        if self.sender_email and self.password and self.recipient_emails:
            self.configured = True
            logger.info("Email alerts configured for %d recipient(s).", len(self.recipient_emails))
        else:
            logger.warning("Email missing credentials in .env file. Email alerts are disabled.")

        # Global cooldown state — shared across all threat types
        self._last_send_time: float = 0.0
        self._lock = threading.Lock()

    def send_alert_async(self, threat_type: str, confidence: float, image_path: str,
                         police_contact: dict | None = None,
                         fire_department: dict | None = None):
        if not self.configured:
            return

        # ── Cooldown check (thread-safe) ──────────────────────────────────
        with self._lock:
            now = time.time()
            elapsed = now - self._last_send_time
            if elapsed < EMAIL_COOLDOWN_SECONDS:
                remaining = EMAIL_COOLDOWN_SECONDS - elapsed
                logger.info(
                    "Email cooldown active — skipping %s alert (%.0fs remaining).",
                    threat_type, remaining,
                )
                return
            # Reserve this slot immediately so parallel threads don't
            # slip through while the email is being sent.
            self._last_send_time = now

        # Start a new thread so we do not block inference
        t = threading.Thread(
            target=self._send_email,
            args=(threat_type, confidence, image_path, police_contact, fire_department),
            daemon=True,
        )
        t.start()

    # ── HTML email builders ───────────────────────────────────────────────

    @staticmethod
    def _build_fire_html(threat_type: str, confidence: float,
                         fire_department: dict | None, image_cid: str) -> str:
        """Build a RED ALERT HTML email for fire/smoke detections."""
        fd_section = ""
        if fire_department:
            fd_section = f"""
            <tr><td colspan="2" style="padding:20px 30px 10px;">
                <table width="100%" style="background:#fff3e0;border-radius:8px;border:2px solid #ff6f00;">
                    <tr><td style="padding:15px 20px;">
                        <h3 style="margin:0 0 10px;color:#e65100;font-size:18px;">🔥 NEAREST FIRE DEPARTMENT</h3>
                        <table style="font-size:15px;color:#333;">
                            <tr><td style="padding:3px 10px 3px 0;font-weight:bold;">Station:</td>
                                <td>{fire_department.get('station_name', 'N/A')}</td></tr>
                            <tr><td style="padding:3px 10px 3px 0;font-weight:bold;">Phone:</td>
                                <td style="color:#d32f2f;font-weight:bold;font-size:17px;">{fire_department.get('phone', 'N/A')}</td></tr>
                            <tr><td style="padding:3px 10px 3px 0;font-weight:bold;">Emergency:</td>
                                <td style="color:#d32f2f;font-weight:bold;font-size:20px;">{fire_department.get('emergency', '101')}</td></tr>
                            <tr><td style="padding:3px 10px 3px 0;font-weight:bold;">Address:</td>
                                <td>{fire_department.get('address', 'N/A')}</td></tr>
                        </table>
                    </td></tr>
                </table>
            </td></tr>"""

        return f"""\
<html>
<body style="margin:0;padding:0;background:#1a1a1a;font-family:Arial,Helvetica,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#1a1a1a;padding:20px 0;">
<tr><td align="center">
<table width="600" cellpadding="0" cellspacing="0" style="background:#ffffff;border-radius:12px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,0.3);">
    <!-- RED ALERT HEADER -->
    <tr><td style="background:linear-gradient(135deg,#d32f2f,#b71c1c);padding:25px 30px;text-align:center;">
        <h1 style="margin:0;color:#ffffff;font-size:28px;letter-spacing:3px;">🚨 RED ALERT 🚨</h1>
        <p style="margin:8px 0 0;color:#ffcdd2;font-size:14px;letter-spacing:1px;">IMMEDIATE ACTION REQUIRED</p>
    </td></tr>

    <!-- THREAT INFO -->
    <tr><td style="padding:25px 30px 15px;">
        <table width="100%" style="background:#ffebee;border-radius:8px;border-left:5px solid #d32f2f;">
            <tr><td style="padding:15px 20px;">
                <p style="margin:0 0 5px;color:#b71c1c;font-size:13px;text-transform:uppercase;letter-spacing:1px;">Threat Detected</p>
                <h2 style="margin:0;color:#d32f2f;font-size:24px;">{threat_type}</h2>
                <p style="margin:8px 0 0;color:#333;font-size:15px;">Confidence: <strong style="color:#d32f2f;">{confidence:.1%}</strong></p>
            </td></tr>
        </table>
    </td></tr>

    <tr><td style="padding:5px 30px;color:#555;font-size:14px;">
        A <strong style="color:#d32f2f;">{threat_type}</strong> has been detected by the security monitoring system. Please take immediate action.
    </td></tr>

    {fd_section}

    <!-- SCREENSHOT -->
    <tr><td style="padding:20px 30px;">
        <p style="margin:0 0 10px;color:#333;font-weight:bold;font-size:14px;">📸 Detection Screenshot:</p>
        <img src="cid:{image_cid}" alt="Detection Screenshot" style="width:100%;border-radius:8px;border:2px solid #e0e0e0;" />
    </td></tr>

    <!-- FOOTER -->
    <tr><td style="background:#f5f5f5;padding:15px 30px;text-align:center;border-top:1px solid #e0e0e0;">
        <p style="margin:0;color:#999;font-size:12px;">Security Monitoring System — Automated Alert</p>
    </td></tr>
</table>
</td></tr>
</table>
</body>
</html>"""

    @staticmethod
    def _build_pistol_html(threat_type: str, confidence: float,
                           police_contact: dict | None, image_cid: str) -> str:
        """Build an alert HTML email for gun/pistol detections."""
        pc_section = ""
        if police_contact:
            pc_section = f"""
            <tr><td colspan="2" style="padding:20px 30px 10px;">
                <table width="100%" style="background:#e3f2fd;border-radius:8px;border:2px solid #1565c0;">
                    <tr><td style="padding:15px 20px;">
                        <h3 style="margin:0 0 10px;color:#0d47a1;font-size:18px;">🚨 NEAREST POLICE STATION</h3>
                        <table style="font-size:15px;color:#333;">
                            <tr><td style="padding:3px 10px 3px 0;font-weight:bold;">Station:</td>
                                <td>{police_contact.get('station_name', 'N/A')}</td></tr>
                            <tr><td style="padding:3px 10px 3px 0;font-weight:bold;">Phone:</td>
                                <td style="color:#1565c0;font-weight:bold;font-size:17px;">{police_contact.get('phone', 'N/A')}</td></tr>
                            <tr><td style="padding:3px 10px 3px 0;font-weight:bold;">Emergency:</td>
                                <td style="color:#d32f2f;font-weight:bold;font-size:20px;">{police_contact.get('emergency', '112')}</td></tr>
                            <tr><td style="padding:3px 10px 3px 0;font-weight:bold;">Address:</td>
                                <td>{police_contact.get('address', 'N/A')}</td></tr>
                        </table>
                    </td></tr>
                </table>
            </td></tr>"""

        return f"""\
<html>
<body style="margin:0;padding:0;background:#1a1a1a;font-family:Arial,Helvetica,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#1a1a1a;padding:20px 0;">
<tr><td align="center">
<table width="600" cellpadding="0" cellspacing="0" style="background:#ffffff;border-radius:12px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,0.3);">
    <!-- HEADER -->
    <tr><td style="background:linear-gradient(135deg,#1565c0,#0d47a1);padding:25px 30px;text-align:center;">
        <h1 style="margin:0;color:#ffffff;font-size:28px;letter-spacing:3px;">⚠️ WEAPON ALERT ⚠️</h1>
        <p style="margin:8px 0 0;color:#bbdefb;font-size:14px;letter-spacing:1px;">CONTACT AUTHORITIES IMMEDIATELY</p>
    </td></tr>

    <!-- THREAT INFO -->
    <tr><td style="padding:25px 30px 15px;">
        <table width="100%" style="background:#e3f2fd;border-radius:8px;border-left:5px solid #1565c0;">
            <tr><td style="padding:15px 20px;">
                <p style="margin:0 0 5px;color:#0d47a1;font-size:13px;text-transform:uppercase;letter-spacing:1px;">Threat Detected</p>
                <h2 style="margin:0;color:#1565c0;font-size:24px;">{threat_type}</h2>
                <p style="margin:8px 0 0;color:#333;font-size:15px;">Confidence: <strong style="color:#d32f2f;">{confidence:.1%}</strong></p>
            </td></tr>
        </table>
    </td></tr>

    <tr><td style="padding:5px 30px;color:#555;font-size:14px;">
        A <strong style="color:#d32f2f;">{threat_type}</strong> has been detected by the security monitoring system. Please contact the authorities immediately.
    </td></tr>

    {pc_section}

    <!-- SCREENSHOT -->
    <tr><td style="padding:20px 30px;">
        <p style="margin:0 0 10px;color:#333;font-weight:bold;font-size:14px;">📸 Detection Screenshot:</p>
        <img src="cid:{image_cid}" alt="Detection Screenshot" style="width:100%;border-radius:8px;border:2px solid #e0e0e0;" />
    </td></tr>

    <!-- FOOTER -->
    <tr><td style="background:#f5f5f5;padding:15px 30px;text-align:center;border-top:1px solid #e0e0e0;">
        <p style="margin:0;color:#999;font-size:12px;">Security Monitoring System — Automated Alert</p>
    </td></tr>
</table>
</td></tr>
</table>
</body>
</html>"""

    @staticmethod
    def _build_default_html(threat_type: str, confidence: float, image_cid: str) -> str:
        """Build a standard alert HTML email for other threats (knife, etc.)."""
        return f"""\
<html>
<body style="margin:0;padding:0;background:#1a1a1a;font-family:Arial,Helvetica,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#1a1a1a;padding:20px 0;">
<tr><td align="center">
<table width="600" cellpadding="0" cellspacing="0" style="background:#ffffff;border-radius:12px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,0.3);">
    <!-- HEADER -->
    <tr><td style="background:linear-gradient(135deg,#e65100,#bf360c);padding:25px 30px;text-align:center;">
        <h1 style="margin:0;color:#ffffff;font-size:28px;letter-spacing:3px;">⚠️ SECURITY ALERT ⚠️</h1>
        <p style="margin:8px 0 0;color:#ffcc80;font-size:14px;letter-spacing:1px;">THREAT DETECTED</p>
    </td></tr>

    <!-- THREAT INFO -->
    <tr><td style="padding:25px 30px 15px;">
        <table width="100%" style="background:#fff3e0;border-radius:8px;border-left:5px solid #e65100;">
            <tr><td style="padding:15px 20px;">
                <p style="margin:0 0 5px;color:#bf360c;font-size:13px;text-transform:uppercase;letter-spacing:1px;">Threat Detected</p>
                <h2 style="margin:0;color:#e65100;font-size:24px;">{threat_type}</h2>
                <p style="margin:8px 0 0;color:#333;font-size:15px;">Confidence: <strong style="color:#d32f2f;">{confidence:.1%}</strong></p>
            </td></tr>
        </table>
    </td></tr>

    <tr><td style="padding:5px 30px;color:#555;font-size:14px;">
        A <strong style="color:#e65100;">{threat_type}</strong> has been detected by the security monitoring system. Please review the attached screenshot.
    </td></tr>

    <!-- SCREENSHOT -->
    <tr><td style="padding:20px 30px;">
        <p style="margin:0 0 10px;color:#333;font-weight:bold;font-size:14px;">📸 Detection Screenshot:</p>
        <img src="cid:{image_cid}" alt="Detection Screenshot" style="width:100%;border-radius:8px;border:2px solid #e0e0e0;" />
    </td></tr>

    <!-- FOOTER -->
    <tr><td style="background:#f5f5f5;padding:15px 30px;text-align:center;border-top:1px solid #e0e0e0;">
        <p style="margin:0;color:#999;font-size:12px;">Security Monitoring System — Automated Alert</p>
    </td></tr>
</table>
</td></tr>
</table>
</body>
</html>"""

    # ── Core send logic ───────────────────────────────────────────────────

    def _send_email(self, threat_type: str, confidence: float, image_path: str,
                    police_contact: dict | None = None,
                    fire_department: dict | None = None):
        try:
            msg = EmailMessage()
            msg["From"] = self.sender_email
            msg["To"] = ", ".join(self.recipient_emails)

            # Choose subject line based on threat type
            if threat_type in ("FIRE", "SMOKE"):
                msg["Subject"] = f"🚨 RED ALERT: {threat_type} Detected — Call Fire Dept!"
            elif threat_type == "PISTOL":
                msg["Subject"] = f"⚠️ WEAPON ALERT: {threat_type} Detected — Contact Police!"
            else:
                msg["Subject"] = f"⚠️ SECURITY ALERT: {threat_type} Detected!"

            # Plain-text fallback
            plain_body = (
                f"SECURITY ALERT\n\n"
                f"Threat Type: {threat_type}\n"
                f"Confidence: {confidence:.2%}\n\n"
                f"Please see the attached screenshot for details.\n"
            )
            if fire_department and threat_type in ("FIRE", "SMOKE"):
                plain_body += (
                    f"\nNEAREST FIRE DEPARTMENT:\n"
                    f"  Station : {fire_department.get('station_name', 'N/A')}\n"
                    f"  Phone   : {fire_department.get('phone', 'N/A')}\n"
                    f"  Emergency: {fire_department.get('emergency', '101')}\n"
                    f"  Address : {fire_department.get('address', 'N/A')}\n"
                )
            if police_contact and threat_type == "PISTOL":
                plain_body += (
                    f"\nNEAREST POLICE STATION:\n"
                    f"  Station : {police_contact.get('station_name', 'N/A')}\n"
                    f"  Phone   : {police_contact.get('phone', 'N/A')}\n"
                    f"  Emergency: {police_contact.get('emergency', '112')}\n"
                    f"  Address : {police_contact.get('address', 'N/A')}\n"
                )
            msg.set_content(plain_body)

            # ── Build HTML version with inline image ──────────────────────
            image_cid = make_msgid(domain="security-system.local")[1:-1]  # strip < >

            if threat_type in ("FIRE", "SMOKE"):
                html = self._build_fire_html(threat_type, confidence, fire_department, image_cid)
            elif threat_type == "PISTOL":
                html = self._build_pistol_html(threat_type, confidence, police_contact, image_cid)
            else:
                html = self._build_default_html(threat_type, confidence, image_cid)

            msg.add_alternative(html, subtype="html")

            # Embed screenshot inline (referenced by cid in the HTML)
            if os.path.exists(image_path):
                with open(image_path, "rb") as f:
                    img_data = f.read()
                ext = os.path.splitext(image_path)[1].lower().lstrip(".")
                img_subtype = ext if ext in ("jpeg", "jpg", "png", "gif", "bmp", "webp") else "jpeg"
                if img_subtype == "jpg":
                    img_subtype = "jpeg"
                msg.get_payload()[1].add_related(
                    img_data, maintype="image", subtype=img_subtype,
                    cid=f"<{image_cid}>",
                    filename=os.path.basename(image_path),
                )
            else:
                logger.warning(f"Screenshot not found at {image_path}. Sending email without image.")

            with smtplib.SMTP("smtp.gmail.com", 587) as server:
                server.starttls()
                server.login(self.sender_email, self.password)
                server.send_message(msg)

            logger.info(f"Successfully sent email alert for {threat_type}.")
        except Exception as e:
            # On failure, reset the cooldown so the next attempt isn't blocked
            with self._lock:
                self._last_send_time = 0.0
            logger.error(f"Failed to send email alert: {e}")
