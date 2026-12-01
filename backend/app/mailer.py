import asyncio
import smtplib
from email.message import EmailMessage

from app.config import get_settings


class MailerConfigError(RuntimeError):
    pass


def _send_sync(to: str, subject: str, body: str) -> None:
    s = get_settings()
    if not s.mailtrap_user or not s.mailtrap_password:
        raise MailerConfigError("Mailtrap user/password missing in .env")
    msg = EmailMessage()
    msg["From"] = "recruiter@rolepilot.test"
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    with smtplib.SMTP(s.mailtrap_host, s.mailtrap_port, timeout=15) as smtp:
        smtp.starttls()
        smtp.login(s.mailtrap_user, s.mailtrap_password)
        smtp.send_message(msg)


async def send_email(to: str, subject: str, body: str) -> None:
    await asyncio.to_thread(_send_sync, to, subject, body)
