# utils/email_alert.py
import os
import smtplib
import threading
from email.message import EmailMessage
from dotenv import load_dotenv

from utils.logger import get_logger

logger = get_logger("email_alert")

class EmailSender:
    def __init__(self):
        # Load environment variables from .env file
        load_dotenv()
        self.sender_email = os.getenv("SENDER_EMAIL")
        self.password = os.getenv("EMAIL_PASSWORD")
        self.recipient_email = os.getenv("RECIPIENT_EMAIL")

        self.configured = False
        if self.sender_email and self.password and self.recipient_email:
            self.configured = True
        else:
            logger.warning("Email missing credentials in .env file. Email alerts are disabled.")

    def send_alert_async(self, threat_type: str, confidence: float, image_path: str):
        if not self.configured:
            return

        # Start a new thread so we do not block inference
        t = threading.Thread(
            target=self._send_email,
            args=(threat_type, confidence, image_path),
            daemon=True
        )
        t.start()

    def _send_email(self, threat_type: str, confidence: float, image_path: str):
        try:
            msg = EmailMessage()
            msg["Subject"] = f"SECURITY ALERT: {threat_type} Detected!"
            msg["From"] = self.sender_email
            msg["To"] = self.recipient_email

            body = (
                f"A security threat was detected by the real-time monitoring system.\n\n"
                f"Threat Type: {threat_type}\n"
                f"Confidence: {confidence:.2%}\n\n"
                f"Please see the attached screenshot for more details."
            )
            msg.set_content(body)

            if os.path.exists(image_path):
                with open(image_path, "rb") as f:
                    img_data = f.read()
                    ext = os.path.splitext(image_path)[1].lower().lstrip(".")
                    img_type = ext if ext in ("jpeg", "jpg", "png", "gif", "bmp", "webp") else "jpeg"
                    if img_type == "jpg":
                        img_type = "jpeg"
                    msg.add_attachment(img_data, maintype="image", subtype=img_type, filename=os.path.basename(image_path))
            else:
                logger.warning(f"Screenshot not found at {image_path}. Sending email without attachment.")

            with smtplib.SMTP("smtp.gmail.com", 587) as server:
                server.starttls()
                server.login(self.sender_email, self.password)
                server.send_message(msg)
                
            logger.info(f"Successfully sent email alert for {threat_type}.")
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
