import base64
import json
import os
import re
import smtplib
import urllib.error
import urllib.parse
import urllib.request
from email.message import EmailMessage
from pathlib import Path


def _load_dotenv() -> None:
    """Load key=value pairs from .env if present (no external dependency required)."""
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        k, v = key.strip(), val.strip().strip('"').strip("'")
        if v:
            os.environ[k] = v


_load_dotenv()


# ==============================================================================
# 0. REAL SMS OTP DELIVERY (Twilio, Fast2SMS, MSG91)
# ==============================================================================
def _normalize_phone(phone_number: str) -> str:
    """Normalize phone number; defaults 10-digit numbers to +91 (India)."""
    digits = re.sub(r"\D", "", (phone_number or "").strip())
    if len(digits) == 10:
        return f"+91{digits}"
    if phone_number.strip().startswith("+"):
        return f"+{digits}"
    return f"+{digits}" if digits else ""


def send_sms_otp(phone_number: str, otp: str, patient_id: str, doctor_id: str) -> tuple[bool, str]:
    """Send a real SMS OTP to the patient's phone using the configured SMS_PROVIDER."""
    _load_dotenv()
    to_phone = _normalize_phone(phone_number)
    if not to_phone:
        return False, "No patient phone number saved on profile."

    provider = os.environ.get("SMS_PROVIDER", "").strip().lower()
    if not provider:
        if os.environ.get("TWILIO_ACCOUNT_SID", "").strip():
            provider = "twilio"
        elif os.environ.get("FAST2SMS_API_KEY", "").strip():
            provider = "fast2sms"
        elif os.environ.get("MSG91_AUTH_KEY", "").strip():
            provider = "msg91"
        else:
            return False, "No SMS_PROVIDER configured in .env."

    sms_body = (
        f"Your Health Record OTP for {patient_id} (Doctor {doctor_id}) is {otp}. "
        "Valid for 5 minutes. Access ends at midnight."
    )

    if provider == "twilio":
        sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
        token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
        from_num = os.environ.get("TWILIO_FROM_NUMBER", "").strip()
        if not (sid and token and from_num):
            return False, "TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, or TWILIO_FROM_NUMBER missing."
        auth = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")
        data = urllib.parse.urlencode({"To": to_phone, "From": from_num, "Body": sms_body}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
            data=data,
            headers={"Authorization": f"Basic {auth}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if 200 <= resp.status < 300:
                    return True, f"SMS OTP sent via Twilio to ***{to_phone[-4:]}"
                return False, f"Twilio returned HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            return False, f"Twilio HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:120]}"
        except Exception as exc:
            return False, f"Twilio error: {exc}"

    elif provider == "fast2sms":
        api_key = os.environ.get("FAST2SMS_API_KEY", "").strip()
        if not api_key:
            return False, "FAST2SMS_API_KEY missing."
        ten_digit = re.sub(r"\D", "", to_phone)[-10:]
        payload = json.dumps(
            {"route": "otp", "variables_values": otp, "numbers": ten_digit}
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://www.fast2sms.com/dev/bulkV2",
            data=payload,
            headers={"authorization": api_key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if 200 <= resp.status < 300:
                    return True, f"SMS OTP sent via Fast2SMS to ***{ten_digit[-4:]}"
                return False, f"Fast2SMS returned HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            return False, f"Fast2SMS HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:120]}"
        except Exception as exc:
            return False, f"Fast2SMS error: {exc}"

    elif provider == "msg91":
        auth_key = os.environ.get("MSG91_AUTH_KEY", "").strip()
        template_id = os.environ.get("MSG91_TEMPLATE_ID", "").strip()
        if not (auth_key and template_id):
            return False, "MSG91_AUTH_KEY or MSG91_TEMPLATE_ID missing."
        mobile = re.sub(r"\D", "", to_phone)
        url = (
            f"https://control.msg91.com/api/v5/otp?"
            f"template_id={urllib.parse.quote(template_id)}&mobile={mobile}&otp={otp}"
        )
        req = urllib.request.Request(url, headers={"authkey": auth_key}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if 200 <= resp.status < 300:
                    return True, f"SMS OTP sent via MSG91 to ***{mobile[-4:]}"
                return False, f"MSG91 returned HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            return False, f"MSG91 HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:120]}"
        except Exception as exc:
            return False, f"MSG91 error: {exc}"

    return False, f"Unsupported SMS_PROVIDER: {provider}"


def _twilio_auth_header() -> tuple[str, str, str]:
    _load_dotenv()
    sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
    if not (sid and token):
        return "", "", ""
    auth = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")
    return sid, token, f"Basic {auth}"


def get_or_create_twilio_verify_service(friendly_name: str = "Smart Health OTP") -> tuple[bool, str]:
    """Return TWILIO_VERIFY_SERVICE_SID from .env, or fetch/create one via Twilio Verify API."""
    _load_dotenv()
    existing_sid = os.environ.get("TWILIO_VERIFY_SERVICE_SID", "").strip()
    if existing_sid:
        return True, existing_sid

    sid, _, auth_hdr = _twilio_auth_header()
    if not sid:
        return False, "TWILIO_ACCOUNT_SID or TWILIO_AUTH_TOKEN missing."

    # Check existing services first
    list_req = urllib.request.Request(
        "https://verify.twilio.com/v2/Services?PageSize=5",
        headers={"Authorization": auth_hdr},
        method="GET",
    )
    try:
        with urllib.request.urlopen(list_req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            services = data.get("services") or []
            if services:
                svc_sid = services[0]["sid"]
                os.environ["TWILIO_VERIFY_SERVICE_SID"] = svc_sid
                return True, svc_sid
    except Exception:
        pass

    # Create a new Verify service automatically
    body = urllib.parse.urlencode({"FriendlyName": friendly_name}).encode("utf-8")
    create_req = urllib.request.Request(
        "https://verify.twilio.com/v2/Services",
        data=body,
        headers={"Authorization": auth_hdr},
        method="POST",
    )
    try:
        with urllib.request.urlopen(create_req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            svc_sid = data.get("sid", "")
            if svc_sid:
                os.environ["TWILIO_VERIFY_SERVICE_SID"] = svc_sid
                return True, svc_sid
            return False, "Twilio Verify did not return a Service SID."
    except urllib.error.HTTPError as exc:
        return False, f"Twilio Verify HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:140]}"
    except Exception as exc:
        return False, f"Twilio Verify error: {exc}"


def send_twilio_verify_otp(phone_number: str) -> tuple[bool, str]:
    """Send an OTP SMS using Twilio Verify (works on Free Trial without error 572006)."""
    to_phone = _normalize_phone(phone_number)
    if not to_phone:
        return False, "No patient phone number saved on profile."

    ok_svc, svc_or_err = get_or_create_twilio_verify_service()
    if not ok_svc:
        return False, svc_or_err

    _, _, auth_hdr = _twilio_auth_header()
    data = urllib.parse.urlencode({"To": to_phone, "Channel": "sms"}).encode("utf-8")
    req = urllib.request.Request(
        f"https://verify.twilio.com/v2/Services/{svc_or_err}/Verifications",
        data=data,
        headers={"Authorization": auth_hdr},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if 200 <= resp.status < 300:
                return True, f"SMS OTP sent via Twilio Verify to ***{to_phone[-4:]}"
            return False, f"Twilio Verify returned HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        return False, f"Twilio Verify HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:140]}"
    except Exception as exc:
        return False, f"Twilio Verify error: {exc}"


def check_twilio_verify_otp(phone_number: str, code: str) -> tuple[bool, str]:
    """Verify an OTP code via Twilio Verify."""
    to_phone = _normalize_phone(phone_number)
    if not to_phone or not (code or "").strip():
        return False, "Missing phone number or OTP code."

    ok_svc, svc_or_err = get_or_create_twilio_verify_service()
    if not ok_svc:
        return False, svc_or_err

    _, _, auth_hdr = _twilio_auth_header()
    data = urllib.parse.urlencode({"To": to_phone, "Code": code.strip()}).encode("utf-8")
    req = urllib.request.Request(
        f"https://verify.twilio.com/v2/Services/{svc_or_err}/VerificationCheck",
        data=data,
        headers={"Authorization": auth_hdr},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            res_data = json.loads(resp.read().decode("utf-8"))
            if res_data.get("status") == "approved":
                return True, "Approved by Twilio Verify"
            return False, f"Twilio Verify status: {res_data.get('status', 'invalid')}"
    except urllib.error.HTTPError as exc:
        return False, f"Twilio Verify HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:140]}"
    except Exception as exc:
        return False, f"Twilio Verify error: {exc}"


# ==============================================================================
# 1. FREE PUSH / OTP DELIVERY (ntfy.sh, Telegram Bot, or Gmail SMTP)
# ==============================================================================
def send_ntfy_message(topic: str, title: str, message: str) -> tuple[bool, str]:
    """Send a free push notification via ntfy.sh (no account or paid plan needed)."""
    topic = (topic or "").strip()
    if not topic:
        return False, "No ntfy topic configured."
    base_url = os.environ.get("NTFY_BASE_URL", "https://ntfy.sh").rstrip("/")
    req = urllib.request.Request(
        f"{base_url}/{topic}",
        data=message.encode("utf-8"),
        headers={"Title": title},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            if 200 <= resp.status < 300:
                return True, f"Sent via ntfy.sh/{topic}"
            return False, f"ntfy returned HTTP {resp.status}"
    except Exception as exc:
        return False, f"ntfy error: {exc}"


def send_telegram_message(chat_id: str, message: str) -> tuple[bool, str]:
    """Send a free message via Telegram Bot API."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = (chat_id or "").strip()
    if not token or not chat_id:
        return False, "TELEGRAM_BOT_TOKEN or chat_id not set."
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": message}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            if 200 <= resp.status < 300:
                return True, "Sent via Telegram Bot"
            return False, f"Telegram returned HTTP {resp.status}"
    except Exception as exc:
        return False, f"Telegram error: {exc}"


def send_email_otp(to_email: str, otp: str, patient_id: str, doctor_id: str) -> tuple[bool, str]:
    """Send OTP via free SMTP (e.g., Gmail App Password)."""
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASS", "").strip()
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip()
    port = int(os.environ.get("SMTP_PORT", "587"))
    to_email = (to_email or "").strip()
    if not (user and password and to_email):
        return False, "SMTP credentials or recipient email not set."

    msg = EmailMessage()
    msg["Subject"] = f"Health Record OTP Consent: {otp}"
    msg["From"] = user
    msg["To"] = to_email
    msg.set_content(
        f"Your 4-digit consent OTP for Health ID {patient_id} (Doctor {doctor_id}) is: {otp}\n"
        "Access expires at midnight today."
    )
    try:
        with smtplib.SMTP(host, port, timeout=10) as server:
            server.starttls()
            server.login(user, password)
            server.send_message(msg)
        return True, f"OTP emailed to {to_email}"
    except Exception as exc:
        return False, f"Email error: {exc}"


def send_free_notification(
    title: str,
    message: str,
    ntfy_topic: str = "",
    telegram_chat_id: str = "",
) -> list[str]:
    """Dispatch notification to all configured free channels (ntfy.sh / Telegram)."""
    results = []
    if ntfy_topic:
        ok, info = send_ntfy_message(ntfy_topic, title, message)
        results.append(info if ok else f"ntfy failed ({info})")
    if telegram_chat_id and os.environ.get("TELEGRAM_BOT_TOKEN", "").strip():
        ok, info = send_telegram_message(telegram_chat_id, f"{title}\n{message}")
        results.append(info if ok else f"Telegram failed ({info})")
    return results


# ==============================================================================
# 2. FREE ABHA VALIDATION & ABDM SANDBOX CLIENT
# ==============================================================================
def validate_abha_format(abha_id: str) -> tuple[bool, str]:
    """Validate India's 14-digit ABHA number format (XX-XXXX-XXXX-XXXX or 14 digits)."""
    cleaned = re.sub(r"[\s-]", "", (abha_id or "").strip())
    if not cleaned:
        return False, "ABHA ID is empty (optional)."
    if re.fullmatch(r"\d{14}", cleaned):
        formatted = f"{cleaned[:2]}-{cleaned[2:6]}-{cleaned[6:10]}-{cleaned[10:14]}"
        return True, f"Valid 14-digit ABHA format ({formatted})."
    return False, "Invalid ABHA format. Expected 14 digits (e.g., 12-3456-7890-1234)."


def get_abdm_sandbox_token() -> tuple[bool, str]:
    """Authenticate against the free ABDM Sandbox using ABDM_CLIENT_ID and ABDM_CLIENT_SECRET."""
    client_id = os.environ.get("ABDM_CLIENT_ID", "").strip()
    client_secret = os.environ.get("ABDM_CLIENT_SECRET", "").strip()
    base_url = os.environ.get("ABDM_BASE_URL", "https://dev.abdm.gov.in/gateway").rstrip("/")
    if not client_id or not client_secret:
        return False, "ABDM_CLIENT_ID / ABDM_CLIENT_SECRET not configured in .env (free at sandbox.abdm.gov.in)."

    payload = json.dumps({"clientId": client_id, "clientSecret": client_secret}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v0.5/sessions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            token = data.get("accessToken")
            if token:
                return True, token
            return False, "ABDM Sandbox did not return an accessToken."
    except urllib.error.HTTPError as exc:
        return False, f"ABDM Sandbox HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return False, f"ABDM Sandbox connection error: {exc}"
