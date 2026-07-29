"""
Email alerting — SMTP (works free with Gmail App Passwords).
- send_crisis_alert(): quick text alert when anomaly.detect_spike() flags a spike.
- send_full_report(): rich HTML report with embedded charts + stats (like the dashboard).
"""
import smtplib
import re
import base64
import uuid
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from email.mime.application import MIMEApplication
import config

_DATA_URI_RE = re.compile(r'data:image/(png|jpeg|jpg);base64,([A-Za-z0-9+/=]+)')


def _embed_inline_images(html: str):
    """Finds every base64 data: image in the HTML and converts it to a cid: reference,
    returning (new_html, [(cid, subtype, raw_bytes), ...]) to attach as inline images.

    Why this matters: base64 data: URIs render fine in a browser or a PDF, but Gmail
    and Outlook commonly strip or refuse to display them inside an email body (their
    image proxies expect a real cid: attachment, not an inline data URI) — this was
    the actual cause of charts not appearing in emailed reports. Converting to cid:
    attachments makes charts render reliably regardless of which module built the HTML."""
    images = []

    def _replace(m):
        subtype, b64data = m.group(1), m.group(2)
        cid = f"chart{len(images)}_{uuid.uuid4().hex[:8]}"
        images.append((cid, subtype, base64.b64decode(b64data)))
        return f"cid:{cid}"

    new_html = _DATA_URI_RE.sub(_replace, html)
    return new_html, images


def _send_html_email(subject: str, html: str, pdf_bytes: bytes = None, pdf_filename: str = "report.pdf"):
    """Shared sender: embeds any data-URI charts as reliable inline cid: images,
    optionally attaches a PDF, and sends via SMTP. Used by both send_full_report
    and send_case_study_report so both get identical, reliable image + PDF handling."""
    if not (config.SMTP_USER and config.SMTP_PASSWORD and config.ALERT_RECIPIENTS):
        print("[alerts] Skipping email — SMTP_USER/PASSWORD/ALERT_RECIPIENTS not set in .env")
        return False

    html, images = _embed_inline_images(html)

    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"] = config.SMTP_USER
    msg["To"] = ", ".join(config.ALERT_RECIPIENTS)

    msg_related = MIMEMultipart("related")
    msg_alt = MIMEMultipart("alternative")
    msg_alt.attach(MIMEText(html, "html"))
    msg_related.attach(msg_alt)

    for cid, subtype, raw_bytes in images:
        img = MIMEImage(raw_bytes, _subtype=subtype)
        img.add_header("Content-ID", f"<{cid}>")
        img.add_header("Content-Disposition", "inline", filename=f"{cid}.{subtype}")
        msg_related.attach(img)

    msg.attach(msg_related)

    if pdf_bytes:
        pdf_part = MIMEApplication(pdf_bytes, _subtype="pdf")
        pdf_part.add_header("Content-Disposition", "attachment", filename=pdf_filename)
        msg.attach(pdf_part)

    try:
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT) as server:
            server.starttls()
            server.login(config.SMTP_USER, config.SMTP_PASSWORD)
            server.sendmail(config.SMTP_USER, config.ALERT_RECIPIENTS, msg.as_string())
        print(f"[alerts] Email sent: '{subject}' "
              f"({len(images)} inline chart(s){', with PDF attachment' if pdf_bytes else ''})")
        return True
    except Exception as e:
        print(f"[alerts] Failed to send email: {e}")
        return False


def send_crisis_alert(brand: str, spike_info: dict):
    if not (config.SMTP_USER and config.SMTP_PASSWORD and config.ALERT_RECIPIENTS):
        print("[alerts] Skipping email — SMTP_USER/PASSWORD/ALERT_RECIPIENTS not set in .env")
        return False

    subject = f"Crisis Alert: Negative sentiment spike for '{brand}'"
    body = (
        f"Brand: {brand}\n\n"
        f"Today's negative mentions: {spike_info['today_count']}\n"
        f"Baseline mean: {spike_info['baseline_mean']}\n"
        f"Baseline std dev: {spike_info['baseline_std']}\n"
        f"Threshold crossed: {spike_info['threshold']}\n\n"
        f"Check the dashboard for full details: streamlit run dashboard.py"
    )

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = config.SMTP_USER
    msg["To"] = ", ".join(config.ALERT_RECIPIENTS)

    try:
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT) as server:
            server.starttls()
            server.login(config.SMTP_USER, config.SMTP_PASSWORD)
            server.sendmail(config.SMTP_USER, config.ALERT_RECIPIENTS, msg.as_string())
        print(f"[alerts] Crisis alert email sent for '{brand}'")
        return True
    except Exception as e:
        print(f"[alerts] Failed to send email: {e}")
        return False


def send_full_report(brand: str, html: str, pdf_bytes: bytes = None):
    """Sends the full report HTML (built by report.build_full_report_html), with
    charts converted to reliable cid: inline images and an optional PDF attachment."""
    return _send_html_email(
        subject=f"Brand Intelligence Report — {brand}",
        html=html,
        pdf_bytes=pdf_bytes,
        pdf_filename=f"report_{brand.replace(' ', '_')}.pdf",
    )


def send_case_study_report(brand: str, html_body: str, pdf_bytes: bytes = None):
    """Sends the full case-study HTML (built by case_study.build_case_study_report).
    Charts are converted from base64 data: URIs to reliable cid: inline attachments
    by _send_html_email (data: URIs are frequently stripped by Gmail/Outlook — cid:
    attachments are the standard, reliable way to inline images in email). If
    pdf_bytes is provided, it's attached as a real downloadable .pdf file too."""
    return _send_html_email(
        subject=f"Brand Intelligence Case Study — {brand}",
        html=html_body,
        pdf_bytes=pdf_bytes,
        pdf_filename=f"case_study_{brand.replace(' ', '_')}.pdf",
    )
