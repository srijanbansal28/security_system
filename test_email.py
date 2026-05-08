#!/usr/bin/env python3
"""Quick test to verify email service is working."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

import smtplib
from email.message import EmailMessage

sender = os.getenv("SENDER_EMAIL")
password = os.getenv("EMAIL_PASSWORD")
recipients_raw = os.getenv("RECIPIENT_EMAIL", "")
recipients = [e.strip() for e in recipients_raw.split(",") if e.strip()]

print(f"Sender:     {sender}")
print(f"Recipients: {recipients}")
print(f"Password:   {'*' * len(password) if password else 'NOT SET'}")
print()

if not sender or not password or not recipients:
    print("❌ Missing credentials in .env file!")
    sys.exit(1)

# Test SMTP connection
print("Testing SMTP connection to smtp.gmail.com:587 ...")
try:
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=10) as server:
        server.starttls()
        print("✅ TLS connection established.")
        server.login(sender, password)
        print("✅ Login successful.")
        
        # Send a test email
        msg = EmailMessage()
        msg["Subject"] = "✅ Security System — Email Test"
        msg["From"] = sender
        msg["To"] = ", ".join(recipients)
        msg.set_content(
            "This is a test email from your Security Detection System.\n\n"
            "If you received this, your email alerts are working correctly! ✅\n"
        )
        server.send_message(msg)
        print(f"✅ Test email sent to: {', '.join(recipients)}")
        
except smtplib.SMTPAuthenticationError as e:
    print(f"❌ Authentication failed: {e}")
    print("   → Check your EMAIL_PASSWORD (must be a 16-char App Password, not your Gmail password)")
except smtplib.SMTPException as e:
    print(f"❌ SMTP error: {e}")
except Exception as e:
    print(f"❌ Connection error: {e}")
