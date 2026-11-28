import smtplib
from email.message import EmailMessage
from .config import settings

def send_email(subject: str, body: str, html_body: str = None):
    if (not settings.email_smtp_server or not settings.email_address or not settings.email_password):
        raise ValueError("Email configuration is incomplete. Please check your .env file.")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings.email_address
    msg["To"] = settings.email_address

    msg.set_content(body)

    if html_body:
        msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP(settings.email_smtp_server, settings.email_smtp_port) as server:
        server.starttls()
        server.login(settings.email_address, settings.email_password)
        server.send_message(msg)