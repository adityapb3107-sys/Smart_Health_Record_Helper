import hashlib
import hmac
import random
import secrets
import sqlite3
from datetime import datetime, timedelta
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB_PATH = "health_records.db"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "patient_reports"


def _ensure_columns(cursor: sqlite3.Cursor, table: str, columns: list[tuple[str, str]]) -> None:
    """Safely add missing columns to an existing SQLite table."""
    cursor.execute(f"PRAGMA table_info({table})")
    existing_cols = {row[1] for row in cursor.fetchall()}
    for col, col_type in columns:
        if col not in existing_cols:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")


def init_db() -> None:
    """Initialize SQLite tables for patients, reports, medicines, consents, OPD queue, and audit logs."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            patient_name TEXT NOT NULL,
            abha_id TEXT DEFAULT '',
            blood_group TEXT DEFAULT 'Unknown',
            allergies TEXT DEFAULT 'None reported',
            current_meds TEXT DEFAULT 'None reported',
            phone_number TEXT DEFAULT '',
            age TEXT DEFAULT '',
            photo_path TEXT DEFAULT '',
            chronic_conditions TEXT DEFAULT 'None reported',
            past_operations TEXT DEFAULT 'None reported',
            habits TEXT DEFAULT '',
            family_history TEXT DEFAULT '',
            reproductive_notes TEXT DEFAULT '',
            ntfy_topic TEXT DEFAULT '',
            telegram_chat_id TEXT DEFAULT '',
            email TEXT DEFAULT '',
            pin_hash TEXT DEFAULT ''
        )
        """
    )
    _ensure_columns(
        cursor,
        "patients",
        [
            ("phone_number", "TEXT DEFAULT ''"),
            ("age", "TEXT DEFAULT ''"),
            ("photo_path", "TEXT DEFAULT ''"),
            ("chronic_conditions", "TEXT DEFAULT 'None reported'"),
            ("past_operations", "TEXT DEFAULT 'None reported'"),
            ("habits", "TEXT DEFAULT ''"),
            ("family_history", "TEXT DEFAULT ''"),
            ("reproductive_notes", "TEXT DEFAULT ''"),
            ("ntfy_topic", "TEXT DEFAULT ''"),
            ("telegram_chat_id", "TEXT DEFAULT ''"),
            ("email", "TEXT DEFAULT ''"),
            ("pin_hash", "TEXT DEFAULT ''"),
        ],
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            patient_name TEXT,
            file_name TEXT NOT NULL,
            file_path TEXT DEFAULT '',
            folder_name TEXT DEFAULT 'General',
            report_date TEXT,
            report_type TEXT,
            doctor_name TEXT,
            summary TEXT,
            raw_text TEXT,
            fbs REAL,
            hba1c REAL,
            bp_sys INTEGER,
            bp_dia INTEGER,
            created_at TEXT NOT NULL
        )
        """
    )
    _ensure_columns(
        cursor,
        "reports",
        [
            ("file_path", "TEXT DEFAULT ''"),
            ("folder_name", "TEXT DEFAULT 'General'"),
            ("fbs", "REAL"),
            ("hba1c", "REAL"),
            ("bp_sys", "INTEGER"),
            ("bp_dia", "INTEGER"),
        ],
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS medicines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            name TEXT NOT NULL,
            dose TEXT DEFAULT '',
            timing TEXT DEFAULT '',
            source_report_id INTEGER,
            is_active INTEGER NOT NULL DEFAULT 1,
            started_at TEXT NOT NULL,
            stopped_at TEXT DEFAULT '',
            notes TEXT DEFAULT ''
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS consents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            doctor_id TEXT NOT NULL,
            doctor_name TEXT NOT NULL,
            granted INTEGER NOT NULL DEFAULT 0,
            expires_at TEXT DEFAULT '',
            otp_code TEXT DEFAULT '',
            otp_verified INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL,
            UNIQUE(patient_id, doctor_id)
        )
        """
    )
    _ensure_columns(
        cursor,
        "consents",
        [
            ("expires_at", "TEXT DEFAULT ''"),
            ("otp_code", "TEXT DEFAULT ''"),
            ("otp_verified", "INTEGER NOT NULL DEFAULT 1"),
            ("otp_expires_at", "TEXT DEFAULT ''"),
        ],
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS opd_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            queue_date TEXT NOT NULL,
            case_paper_no INTEGER NOT NULL,
            patient_id TEXT NOT NULL,
            doctor_id TEXT NOT NULL,
            complaint TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'Waiting',
            created_at TEXT NOT NULL
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            doctor_id TEXT NOT NULL,
            action TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )

    conn.commit()
    conn.close()


# --- Patient Profile & Family Profiles ---
def upsert_patient_profile(
    patient_id: str,
    patient_name: str,
    abha_id: str,
    blood_group: str,
    allergies: str,
    current_meds: str,
    phone_number: str = "",
    age: str = "",
    photo_path: str = "",
    chronic_conditions: str = "None reported",
    past_operations: str = "None reported",
    habits: str = "",
    family_history: str = "",
    reproductive_notes: str = "",
    ntfy_topic: str = "",
    telegram_chat_id: str = "",
    email: str = "",
) -> None:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO patients (
            patient_id, patient_name, abha_id, blood_group, allergies, current_meds,
            phone_number, age, photo_path, chronic_conditions, past_operations,
            habits, family_history, reproductive_notes, ntfy_topic, telegram_chat_id, email
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(patient_id) DO UPDATE SET
            patient_name = excluded.patient_name,
            abha_id = excluded.abha_id,
            blood_group = excluded.blood_group,
            allergies = excluded.allergies,
            current_meds = excluded.current_meds,
            phone_number = excluded.phone_number,
            age = excluded.age,
            photo_path = CASE WHEN excluded.photo_path != '' THEN excluded.photo_path ELSE patients.photo_path END,
            chronic_conditions = excluded.chronic_conditions,
            past_operations = excluded.past_operations,
            habits = excluded.habits,
            family_history = excluded.family_history,
            reproductive_notes = excluded.reproductive_notes,
            ntfy_topic = excluded.ntfy_topic,
            telegram_chat_id = excluded.telegram_chat_id,
            email = excluded.email
        """,
        (
            patient_id.strip(),
            patient_name.strip(),
            abha_id.strip(),
            blood_group.strip(),
            allergies.strip(),
            current_meds.strip(),
            phone_number.strip(),
            age.strip(),
            photo_path.strip(),
            chronic_conditions.strip() or "None reported",
            past_operations.strip() or "None reported",
            habits.strip(),
            family_history.strip(),
            reproductive_notes.strip(),
            ntfy_topic.strip(),
            telegram_chat_id.strip(),
            email.strip(),
        ),
    )
    conn.commit()
    conn.close()


def get_patient_profile(patient_id: str) -> dict:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id.strip(),))
    row = cursor.fetchone()
    conn.close()
    if row:
        return dict(row)
    return {
        "patient_id": patient_id.strip(),
        "patient_name": patient_id.strip(),
        "abha_id": "",
        "blood_group": "Unknown",
        "allergies": "None reported",
        "current_meds": "None reported",
        "phone_number": "",
        "age": "",
        "photo_path": "",
        "chronic_conditions": "None reported",
        "past_operations": "None reported",
        "habits": "",
        "family_history": "",
        "reproductive_notes": "",
        "ntfy_topic": "",
        "telegram_chat_id": "",
        "email": "",
    }


def get_all_phone_numbers() -> list[str]:
    """Return distinct non-empty phone numbers registered for family profiles."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT DISTINCT phone_number FROM patients WHERE phone_number IS NOT NULL AND phone_number != '' ORDER BY phone_number ASC"
    )
    phones = [row[0] for row in cursor.fetchall()]
    conn.close()
    return phones


def get_family_profiles(phone_number: str) -> list[dict]:
    """Return all patient profiles linked to a shared phone number."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM patients WHERE phone_number = ? ORDER BY patient_id ASC",
        (phone_number.strip(),),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def _hash_pin(pin: str, salt: str | None = None) -> str:
    """Hash a patient PIN/password using PBKDF2-HMAC-SHA256."""
    use_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), use_salt.encode("utf-8"), 100_000).hex()
    return f"{use_salt}${digest}"


def _verify_pin_hash(pin: str, stored_hash: str) -> bool:
    """Constant-time verification of a PIN against a stored salt$digest string."""
    if not stored_hash or "$" not in stored_hash:
        return False
    salt, _ = stored_hash.split("$", 1)
    return hmac.compare_digest(_hash_pin(pin, salt), stored_hash)


def patient_exists(patient_id: str) -> bool:
    """Return True if a patient_id exists in patients or reports."""
    pid = patient_id.strip()
    if not pid:
        return False
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT 1 FROM patients WHERE patient_id = ? UNION SELECT 1 FROM reports WHERE patient_id = ? LIMIT 1",
        (pid, pid),
    )
    found = cursor.fetchone() is not None
    conn.close()
    return found


def has_patient_pin(patient_id: str) -> bool:
    """Return True if the patient has a PIN/password configured."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT pin_hash FROM patients WHERE patient_id = ?", (patient_id.strip(),))
    row = cursor.fetchone()
    conn.close()
    return bool(row and row[0])


def set_patient_pin(patient_id: str, pin: str) -> None:
    """Set or update the hashed PIN/password for a patient."""
    pid = patient_id.strip()
    hashed = _hash_pin(pin)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM patients WHERE patient_id = ?", (pid,))
    if cursor.fetchone():
        cursor.execute("UPDATE patients SET pin_hash = ? WHERE patient_id = ?", (hashed, pid))
    else:
        cursor.execute(
            "INSERT INTO patients (patient_id, patient_name, pin_hash) VALUES (?, ?, ?)",
            (pid, pid, hashed),
        )
    conn.commit()
    conn.close()


def verify_patient_pin(patient_id: str, pin: str) -> bool:
    """Verify a patient's PIN/password against the stored hash."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT pin_hash FROM patients WHERE patient_id = ?", (patient_id.strip(),))
    row = cursor.fetchone()
    conn.close()
    if not row or not row[0]:
        return False
    return _verify_pin_hash(pin, row[0])


def authenticate_family_phone(phone_number: str, pin: str) -> list[dict]:
    """Return family profiles linked to phone_number whose PIN matches."""
    profiles = get_family_profiles(phone_number)
    return [p for p in profiles if p.get("pin_hash") and _verify_pin_hash(pin, p["pin_hash"])]


def get_all_patients() -> list[str]:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT patient_id FROM patients
        UNION
        SELECT patient_id FROM reports
        ORDER BY patient_id ASC
        """
    )
    patients = [row[0] for row in cursor.fetchall()]
    conn.close()
    return patients


# --- Privacy Guard (Consent, Daily Expiry, OTP & Audit) ---
def _today_midnight() -> str:
    return datetime.now().strftime("%Y-%m-%dT23:59:59")


def set_consent(
    patient_id: str,
    doctor_id: str,
    doctor_name: str,
    granted: bool,
    daily_only: bool = True,
) -> None:
    expires_at = _today_midnight() if (granted and daily_only) else ""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO consents (patient_id, doctor_id, doctor_name, granted, expires_at, otp_code, otp_verified, updated_at)
        VALUES (?, ?, ?, ?, ?, '', 1, ?)
        ON CONFLICT(patient_id, doctor_id) DO UPDATE SET
            doctor_name = excluded.doctor_name,
            granted = excluded.granted,
            expires_at = excluded.expires_at,
            otp_verified = 1,
            updated_at = excluded.updated_at
        """,
        (
            patient_id.strip(),
            doctor_id.strip(),
            doctor_name.strip(),
            1 if granted else 0,
            expires_at,
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    conn.close()


def create_otp_consent_request(patient_id: str, doctor_id: str, doctor_name: str) -> str:
    """Generate a 4-digit OTP valid for 5 minutes for hospital counter consent."""
    otp = f"{random.randint(1000, 9999)}"
    now = datetime.now()
    otp_expires_at = (now + timedelta(minutes=5)).isoformat(timespec="seconds")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO consents (patient_id, doctor_id, doctor_name, granted, expires_at, otp_code, otp_verified, otp_expires_at, updated_at)
        VALUES (?, ?, ?, 0, '', ?, 0, ?, ?)
        ON CONFLICT(patient_id, doctor_id) DO UPDATE SET
            doctor_name = excluded.doctor_name,
            granted = 0,
            otp_code = excluded.otp_code,
            otp_verified = 0,
            otp_expires_at = excluded.otp_expires_at,
            updated_at = excluded.updated_at
        """,
        (
            patient_id.strip(),
            doctor_id.strip(),
            doctor_name.strip(),
            otp,
            otp_expires_at,
            now.isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    conn.close()
    return otp


def verify_otp_consent(patient_id: str, doctor_id: str, otp_code: str) -> bool:
    """Verify 4-digit OTP (within 5-minute window) and grant access until midnight today."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT otp_code, otp_expires_at FROM consents WHERE patient_id = ? AND doctor_id = ?",
        (patient_id.strip(), doctor_id.strip()),
    )
    row = cursor.fetchone()
    if not row or not row[0] or row[0] != otp_code.strip():
        conn.close()
        return False

    otp_exp = row[1] or ""
    if otp_exp and datetime.now().isoformat(timespec="seconds") > otp_exp:
        conn.close()
        return False

    cursor.execute(
        """
        UPDATE consents
        SET granted = 1, otp_verified = 1, otp_code = '', otp_expires_at = '', expires_at = ?, updated_at = ?
        WHERE patient_id = ? AND doctor_id = ?
        """,
        (
            _today_midnight(),
            datetime.now().isoformat(timespec="seconds"),
            patient_id.strip(),
            doctor_id.strip(),
        ),
    )
    conn.commit()
    conn.close()
    return True


def grant_consent_after_external_otp(patient_id: str, doctor_id: str, doctor_name: str) -> None:
    """Grant today's consent after an external OTP provider (e.g. Twilio Verify) approves the code."""
    set_consent(patient_id, doctor_id, doctor_name, granted=True, daily_only=True)


def expire_opd_consents(doctor_id: str | None = None) -> int:
    """End active consents when OPD closes."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now_iso = datetime.now().isoformat(timespec="seconds")
    if doctor_id:
        cursor.execute(
            "UPDATE consents SET granted = 0, expires_at = ?, updated_at = ? WHERE doctor_id = ? AND granted = 1",
            (now_iso, now_iso, doctor_id.strip()),
        )
    else:
        cursor.execute(
            "UPDATE consents SET granted = 0, expires_at = ?, updated_at = ? WHERE granted = 1",
            (now_iso, now_iso),
        )
    changed = cursor.rowcount
    conn.commit()
    conn.close()
    return changed


def check_consent(patient_id: str, doctor_id: str) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT granted, expires_at FROM consents WHERE patient_id = ? AND doctor_id = ?",
        (patient_id.strip(), doctor_id.strip()),
    )
    row = cursor.fetchone()
    conn.close()
    if not row or row[0] != 1:
        return False
    expires_at = row[1] or ""
    if expires_at and datetime.now().isoformat(timespec="seconds") > expires_at:
        return False
    return True


def get_patient_consents(patient_id: str) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT doctor_id, doctor_name, granted, expires_at, updated_at FROM consents WHERE patient_id = ?",
        (patient_id.strip(),),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def log_access(patient_id: str, doctor_id: str, action: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO audit_logs (patient_id, doctor_id, action, timestamp) VALUES (?, ?, ?, ?)",
        (
            patient_id.strip(),
            doctor_id.strip(),
            action,
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    conn.close()


def get_audit_logs(patient_id: str) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT doctor_id, action, timestamp FROM audit_logs WHERE patient_id = ? ORDER BY id DESC LIMIT 50",
        (patient_id.strip(),),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


# --- Reports, Folders & Timeline ---
def save_report(
    patient_id: str,
    patient_name: str,
    file_name: str,
    metadata: dict,
    raw_text: str,
    file_path: str = "",
    folder_name: str = "",
) -> int:
    resolved_folder = (folder_name or metadata.get("report_type") or "General").strip()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO reports (
            patient_id, patient_name, file_name, file_path, folder_name, report_date,
            report_type, doctor_name, summary, raw_text,
            fbs, hba1c, bp_sys, bp_dia, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            patient_id.strip(),
            patient_name.strip() or patient_id.strip(),
            file_name,
            file_path,
            resolved_folder,
            metadata.get("report_date", "Unknown"),
            metadata.get("report_type", "Medical Report"),
            metadata.get("doctor_name", "Unknown"),
            metadata.get("summary", ""),
            raw_text,
            metadata.get("fbs"),
            metadata.get("hba1c"),
            metadata.get("bp_sys"),
            metadata.get("bp_dia"),
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    report_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return report_id


def update_report_folder(report_id: int, folder_name: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE reports SET folder_name = ? WHERE id = ?",
        (folder_name.strip() or "General", report_id),
    )
    conn.commit()
    conn.close()


def get_folders(patient_id: str) -> list[str]:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT DISTINCT COALESCE(NULLIF(folder_name, ''), COALESCE(report_type, 'General')) FROM reports WHERE patient_id = ? ORDER BY 1 ASC",
        (patient_id.strip(),),
    )
    folders = [row[0] for row in cursor.fetchall()]
    conn.close()
    return folders


def get_timeline(patient_id: str) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, patient_id, patient_name, file_name, file_path,
               COALESCE(NULLIF(folder_name, ''), COALESCE(report_type, 'General')) AS folder_name,
               report_date, report_type, doctor_name, summary, raw_text,
               fbs, hba1c, bp_sys, bp_dia, created_at
        FROM reports
        WHERE patient_id = ?
        ORDER BY
            CASE WHEN report_date IS NULL OR report_date = 'Unknown' THEN 1 ELSE 0 END,
            report_date ASC,
            id ASC
        """,
        (patient_id.strip(),),
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


# --- Medicines Management ---
def add_medicine(
    patient_id: str,
    name: str,
    dose: str = "",
    timing: str = "",
    source_report_id: int | None = None,
    notes: str = "",
) -> int:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO medicines (patient_id, name, dose, timing, source_report_id, is_active, started_at, notes)
        VALUES (?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (
            patient_id.strip(),
            name.strip(),
            dose.strip(),
            timing.strip(),
            source_report_id,
            datetime.now().strftime("%Y-%m-%d"),
            notes.strip(),
        ),
    )
    med_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return med_id


def get_medicines(patient_id: str, active_only: bool | None = None) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    sql = "SELECT * FROM medicines WHERE patient_id = ?"
    params: list = [patient_id.strip()]
    if active_only is True:
        sql += " AND is_active = 1"
    elif active_only is False:
        sql += " AND is_active = 0"
    sql += " ORDER BY is_active DESC, id DESC"
    cursor.execute(sql, params)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def toggle_medicine(med_id: int, is_active: bool) -> None:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    stopped_at = "" if is_active else datetime.now().strftime("%Y-%m-%d")
    cursor.execute(
        "UPDATE medicines SET is_active = ?, stopped_at = ? WHERE id = ?",
        (1 if is_active else 0, stopped_at, med_id),
    )
    conn.commit()
    conn.close()


# --- Daily OPD Queue ---
def add_to_opd_queue(patient_id: str, doctor_id: str, complaint: str = "") -> int:
    today = datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT COALESCE(MAX(case_paper_no), 0) + 1 FROM opd_queue WHERE queue_date = ? AND doctor_id = ?",
        (today, doctor_id.strip()),
    )
    next_num = cursor.fetchone()[0]
    cursor.execute(
        """
        INSERT INTO opd_queue (queue_date, case_paper_no, patient_id, doctor_id, complaint, status, created_at)
        VALUES (?, ?, ?, ?, ?, 'Waiting', ?)
        """,
        (
            today,
            next_num,
            patient_id.strip(),
            doctor_id.strip(),
            complaint.strip(),
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    conn.close()
    return next_num


def get_opd_queue(doctor_id: str, queue_date: str | None = None) -> list[dict]:
    target_date = queue_date or datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT q.*, p.patient_name, p.age, p.photo_path
        FROM opd_queue q
        LEFT JOIN patients p ON q.patient_id = p.patient_id
        WHERE q.doctor_id = ? AND q.queue_date = ?
        ORDER BY q.case_paper_no ASC
        """,
        (doctor_id.strip(), target_date),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def update_queue_status(queue_id: int, status: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("UPDATE opd_queue SET status = ? WHERE id = ?", (status, queue_id))
    conn.commit()
    conn.close()


# --- Dangerous Value Alerts ---
def get_health_alerts(patient_id: str) -> list[dict]:
    """Check recorded Sugar/BP values against clinical danger thresholds."""
    records = get_timeline(patient_id)
    alerts = []
    for r in reversed(records):
        date_str = r.get("report_date") or "Unknown"
        fbs = r.get("fbs")
        hba1c = r.get("hba1c")
        bp_sys = r.get("bp_sys")
        bp_dia = r.get("bp_dia")

        if fbs is not None:
            if fbs >= 250:
                alerts.append({"level": "danger", "message": f"[{date_str}] Very high Fasting Sugar ({fbs} mg/dL). Please see a doctor soon."})
            elif fbs < 70:
                alerts.append({"level": "danger", "message": f"[{date_str}] Low Fasting Sugar ({fbs} mg/dL). Please see a doctor soon."})
        if hba1c is not None and hba1c >= 9.0:
            alerts.append({"level": "warning", "message": f"[{date_str}] High HbA1c ({hba1c}%). Please consult your doctor soon."})
        if bp_sys is not None and bp_dia is not None:
            if bp_sys >= 180 or bp_dia >= 120:
                alerts.append({"level": "danger", "message": f"[{date_str}] Severely high Blood Pressure ({bp_sys}/{bp_dia}). Seek medical care soon."})
            elif bp_sys < 90 or bp_dia < 60:
                alerts.append({"level": "warning", "message": f"[{date_str}] Low Blood Pressure ({bp_sys}/{bp_dia}). Consult a doctor if feeling dizzy."})
    return alerts


# --- ChromaDB (RAG) ---
def _get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def add_to_chroma(
    report_id: int,
    patient_id: str,
    file_name: str,
    metadata: dict,
    raw_text: str,
) -> int:
    if not raw_text or not raw_text.strip():
        return 0

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_text(raw_text)
    if not chunks:
        return 0

    collection = _get_chroma_collection()
    ids = [f"rep_{report_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "patient_id": patient_id.strip(),
            "report_id": str(report_id),
            "file_name": file_name,
            "report_date": metadata.get("report_date", "Unknown"),
            "report_type": metadata.get("report_type", "Medical Report"),
            "doctor_name": metadata.get("doctor_name", "Unknown"),
        }
        for _ in chunks
    ]

    collection.upsert(documents=chunks, metadatas=metadatas, ids=ids)
    return len(chunks)


def sync_patient_to_chroma(patient_id: str) -> int:
    records = get_timeline(patient_id)
    total_chunks = 0
    for r in records:
        meta = {
            "report_date": r.get("report_date", "Unknown"),
            "report_type": r.get("report_type", "Medical Report"),
            "doctor_name": r.get("doctor_name", "Unknown"),
        }
        total_chunks += add_to_chroma(
            report_id=r["id"],
            patient_id=patient_id,
            file_name=r["file_name"],
            metadata=meta,
            raw_text=r.get("raw_text") or "",
        )
    return total_chunks


def search_chroma(patient_id: str, query: str, k: int = 4) -> list[dict]:
    pid = patient_id.strip()
    collection = _get_chroma_collection()

    existing = collection.get(where={"patient_id": pid})
    if not existing.get("ids"):
        sync_patient_to_chroma(pid)
        existing = collection.get(where={"patient_id": pid})

    total_docs = len(existing.get("ids", []))
    if total_docs == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(k, total_docs),
        where={"patient_id": pid},
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    return [{"text": doc, "metadata": meta} for doc, meta in zip(docs, metas)]