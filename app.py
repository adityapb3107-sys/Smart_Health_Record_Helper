import re
import sqlite3
from io import BytesIO
from pathlib import Path
import pandas as pd
import qrcode
import streamlit as st

from db_manager import (
    DB_PATH,
    add_medicine,
    add_to_chroma,
    add_to_opd_queue,
    authenticate_family_phone,
    check_consent,
    create_otp_consent_request,
    expire_opd_consents,
    get_all_patients,
    get_all_phone_numbers,
    get_audit_logs,
    get_family_profiles,
    get_folders,
    get_health_alerts,
    get_medicines,
    get_opd_queue,
    get_patient_consents,
    get_patient_profile,
    get_timeline,
    grant_consent_after_external_otp,
    has_patient_pin,
    init_db,
    log_access,
    patient_exists,
    save_report,
    set_consent,
    set_patient_pin,
    toggle_medicine,
    update_queue_status,
    update_report_folder,
    upsert_patient_profile,
    verify_otp_consent,
    verify_patient_pin,
)
from ocr_parser import DEFAULT_MODEL, extract_text, parse_metadata
from external_services import (
    check_twilio_verify_otp,
    get_abdm_sandbox_token,
    send_email_otp,
    send_free_notification,
    send_sms_otp,
    send_twilio_verify_otp,
    validate_abha_format,
)
from rag_agent import (
    answer_doctor_question,
    answer_patient_question,
    check_medicine_safety,
    explain_for_patient,
    generate_clinical_summary,
)
from reminder_worker import run_reminders_once

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
PHOTO_DIR = UPLOAD_DIR / "photos"
PHOTO_DIR.mkdir(exist_ok=True)

UI_STRINGS = {
    "English": {
        "app_title": "Smart Health Helper",
        "patient_title": "👤 Patient Health Locker",
        "doctor_title": "👨‍⚕️ Doctor Clinical Dashboard",
        "overview_tab": "🏠 Overview & Profile",
        "upload_tab": "📤 Upload & Verify",
        "folders_tab": "📁 Folders & Timeline",
        "meds_tab": "💊 Medicines",
        "helper_tab": "🗣️ Information Agent",
        "consent_tab": "🔐 Consent & Audit",
        "qr_tab": "🚨 Emergency & ID Card",
    },
    "हिन्दी (Hindi)": {
        "app_title": "स्मार्ट हेल्थ हेल्पर",
        "patient_title": "👤 मरीज़ का स्वास्थ्य लॉकर",
        "doctor_title": "👨‍⚕️ डॉक्टर क्लिनिकल डैशबोर्ड",
        "overview_tab": "🏠 सारांश और प्रोफ़ाइल",
        "upload_tab": "📤 रिपोर्ट अपलोड",
        "folders_tab": "📁 फ़ोल्डर और टाइमलाइन",
        "meds_tab": "💊 दवाइयाँ",
        "helper_tab": "🗣️ जानकारी सहायक",
        "consent_tab": "🔐 अनुमति और लॉग",
        "qr_tab": "🚨 आपातकालीन कार्ड",
    },
}


def _safe_float(val: str):
    match = re.search(r"-?\d+(?:\.\d+)?", val or "")
    return float(match.group()) if match else None


def _safe_int(val: str):
    num = _safe_float(val)
    return int(round(num)) if num is not None else None


def _render_graphs(records: list[dict]) -> None:
    """Render Blood Sugar and Blood Pressure line charts from timeline records."""
    if not records:
        st.info("No reports available.")
        return

    vdf = pd.DataFrame(records)[["report_date", "fbs", "hba1c", "bp_sys", "bp_dia"]]
    vdf = vdf[vdf["report_date"].notna() & (vdf["report_date"] != "Unknown")].copy()
    for col in ["fbs", "hba1c", "bp_sys", "bp_dia"]:
        vdf[col] = pd.to_numeric(vdf[col], errors="coerce")

    if not vdf.empty:
        vdf = vdf.groupby("report_date", as_index=True).mean().sort_index()

    sugar_df = vdf[["fbs", "hba1c"]].dropna(how="all") if not vdf.empty else pd.DataFrame()
    bp_df = vdf[["bp_sys", "bp_dia"]].dropna(how="all") if not vdf.empty else pd.DataFrame()

    if not sugar_df.empty:
        st.markdown("**Blood Sugar (FBS & HbA1c)**")
        st.line_chart(sugar_df)
    else:
        st.info("No numeric Sugar (FBS / HbA1c) values recorded yet.")

    if not bp_df.empty:
        st.markdown("**Blood Pressure (Systolic / Diastolic)**")
        st.line_chart(bp_df)
    else:
        st.info("No numeric Blood Pressure values recorded yet.")


def _render_emergency_card(patient_id: str) -> None:
    """Public/unauthenticated Emergency Card showing only blood group, allergies, and key meds."""
    profile = get_patient_profile(patient_id)
    active_meds = get_medicines(patient_id, active_only=True)
    meds_summary = (
        ", ".join(f"{m['name']} ({m['dose']})".strip() for m in active_meds)
        if active_meds
        else profile["current_meds"]
    )

    st.error("🚨 EMERGENCY MEDICAL CARD (Visible Without Login)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Health ID", patient_id)
    c2.metric("Name", profile["patient_name"])
    c3.metric("Blood Group", profile["blood_group"])
    st.warning(f"**Known Allergies:** {profile['allergies']}")
    st.info(f"**Key Active Medicines:** {meds_summary}")
    st.caption("For privacy, full medical history and past reports are hidden on the emergency card.")


def _get_platform_stats() -> dict[str, int]:
    """Fetch live counts for the Home page snapshot."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    patients_count = cur.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    reports_count = cur.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
    meds_count = cur.execute("SELECT COUNT(*) FROM medicines WHERE is_active = 1").fetchone()[0]
    conn.close()
    return {"patients": patients_count, "reports": reports_count, "active_meds": meds_count}


def _inject_custom_css(senior: bool) -> None:
    """Inject modern medical-grade styling across every page, tab, card, and metric."""
    senior_css = (
        "html, body, [class*='css'] { font-size: 1.15rem !important; } "
        ".stButton > button { min-height: 3rem !important; font-size: 1.1rem !important; }"
        if senior
        else ""
    )
    st.markdown(
        f"""
        <style>
        {senior_css}
        /* Global Metric Cards */
        [data-testid="stMetric"] {{
            background: rgba(148, 163, 184, 0.07);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-left: 4px solid #14b8a6;
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
        }}
        /* Modern Pill Tabs across all portals */
        [data-baseweb="tab-list"] {{
            gap: 0.45rem;
            background: rgba(148, 163, 184, 0.07);
            padding: 0.35rem;
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.18);
        }}
        [data-baseweb="tab"] {{
            border-radius: 10px !important;
            padding: 0.45rem 0.95rem !important;
            font-weight: 600 !important;
        }}
        [aria-selected="true"][data-baseweb="tab"] {{
            background: linear-gradient(135deg, #0e7490, #14b8a6) !important;
            color: #ffffff !important;
        }}
        /* Forms, Expanders & Primary Buttons */
        [data-testid="stForm"], [data-testid="stExpander"] {{
            border-radius: 14px !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            background: rgba(148, 163, 184, 0.03) !important;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #0e7490, #14b8a6) !important;
            border: none !important;
            border-radius: 10px !important;
            color: #ffffff !important;
            font-weight: 600 !important;
        }}
        .stButton > button {{
            border-radius: 10px !important;
        }}
        /* Hero & Page Headers */
        .hero-box {{
            background: linear-gradient(135deg, #0f172a 0%, #0e7490 55%, #14b8a6 100%);
            padding: 2.2rem 2.4rem;
            border-radius: 18px;
            color: #ffffff;
            box-shadow: 0 14px 35px rgba(14, 116, 144, 0.25);
            margin-bottom: 1.5rem;
        }}
        .page-header {{
            background: linear-gradient(135deg, #0f172a 0%, #155e75 65%, #0d9488 100%);
            padding: 1.35rem 1.75rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(14, 116, 144, 0.2);
        }}
        .page-header h1 {{
            font-size: 1.85rem;
            font-weight: 800;
            margin: 0 0 0.25rem 0;
        }}
        .page-header p {{
            margin: 0 0 0.65rem 0;
            opacity: 0.9;
            font-size: 0.96rem;
        }}
        .hero-title {{
            font-size: 2.4rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
        }}
        .hero-sub {{
            font-size: 1.08rem;
            opacity: 0.92;
            margin-bottom: 1rem;
        }}
        .pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .pill {{
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            padding: 0.25rem 0.8rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .portal-card, .glass-card {{
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(148, 163, 184, 0.06);
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        .portal-card {{
            min-height: 215px;
        }}
        .portal-card:hover {{
            transform: translateY(-3px);
            border-color: #14b8a6;
        }}
        .portal-card h3 {{
            margin-top: 0;
            margin-bottom: 0.45rem;
        }}
        .step-badge {{
            display: inline-block;
            background: #0e7490;
            color: #ffffff;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_page_header(title: str, subtitle: str, pills: list[str]) -> None:
    """Render a consistent modern gradient header banner for any portal."""
    pills_html = "".join(f'<span class="pill">{p}</span>' for p in pills)
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div class="pill-row">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _switch_portal(target_portal: str) -> None:
    st.session_state["active_portal"] = target_portal


st.set_page_config(page_title="Smart Health Record Helper", page_icon="🩺", layout="wide")
init_db()

# --- Public No-Login Emergency Card Route (?emergency=P001) ---
emergency_pid = st.query_params.get("emergency")
if emergency_pid:
    _render_emergency_card(str(emergency_pid))
    st.stop()

# --- Sidebar: Language, Senior Mode, Role & Model ---
ui_lang = st.sidebar.selectbox("🌐 UI Language", list(UI_STRINGS.keys()))
T = UI_STRINGS[ui_lang]
senior_mode = st.sidebar.checkbox("🔍 Large & Simple Mode (Senior Friendly)")
_inject_custom_css(senior_mode)

st.sidebar.title(f"🩺 {T['app_title']}")
st.sidebar.caption("100% Local AI: MedGemma 1.5 4B")

PORTALS = [
    "🏠 Home",
    "👤 Patient Portal",
    "🏥 Hospital Counter & OPD Queue",
    "👨‍⚕️ Doctor Portal",
]
if "active_portal" not in st.session_state:
    st.session_state["active_portal"] = "🏠 Home"

role = st.sidebar.radio("Select Portal", PORTALS, key="active_portal")
model_name = st.sidebar.text_input("Ollama Model Tag", value=DEFAULT_MODEL)
existing_patients = get_all_patients()

# ==============================================================================
# HOME LANDING PAGE
# ==============================================================================
if role == "🏠 Home":
    stats = _get_platform_stats()
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">🩺 Smart AI Health Record</div>
            <div class="hero-sub">
                One digital health locker for every patient — upload any report, organise automatically into folders,
                track medicines, and share consent-gated 1-page summaries with doctors.
            </div>
            <div class="pill-row">
                <span class="pill">🔒 OTP & Daily Consent-Gated</span>
                <span class="pill">🧠 100% Local MedGemma 1.5 4B</span>
                <span class="pill">📁 Auto-Sorted Folders</span>
                <span class="pill">🚨 No-Login Emergency QR</span>
                <span class="pill">🌐 Multi-Language + Senior Mode</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Registered Profiles", stats["patients"])
    m2.metric("Reports Indexed", stats["reports"])
    m3.metric("Active Medicines", stats["active_meds"])
    m4.metric("Privacy Mode", "Midnight Expiry")

    st.markdown("### Choose Your Workspace")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="portal-card">
                <span class="step-badge">FOR PATIENTS & FAMILIES</span>
                <h3>👤 Patient Health Locker</h3>
                <p>Upload PDFs, camera photos, or Excel sheets. Auto-file into folders, manage active/stopped
                medicines, get dangerous-value alerts, and ask the plain-language Information Agent.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open Patient Locker →",
            use_container_width=True,
            type="primary",
            on_click=_switch_portal,
            args=("👤 Patient Portal",),
        )

    with c2:
        st.markdown(
            """
            <div class="portal-card">
                <span class="step-badge">FOR HOSPITAL RECEPTION</span>
                <h3>🏥 Counter & OPD Queue</h3>
                <p>Look up a patient's Health ID, send a real 5-minute OTP to their phone, verify consent,
                assign a Case Paper number, and close OPD access at the end of the day.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open Hospital Counter →",
            use_container_width=True,
            on_click=_switch_portal,
            args=("🏥 Hospital Counter & OPD Queue",),
        )

    with c3:
        st.markdown(
            """
            <div class="portal-card">
                <span class="step-badge">FOR DOCTORS</span>
                <h3>👨‍⚕️ Clinical Dashboard</h3>
                <p>Pick patients from today's OPD queue, verify identity, view the 7-point 1-page summary,
                inspect Sugar/BP trends, check drug clashes, and ask cited RAG questions.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open Doctor Dashboard →",
            use_container_width=True,
            on_click=_switch_portal,
            args=("👨‍⚕️ Doctor Portal",),
        )

    st.divider()
    f1, f2 = st.columns([2, 1])
    with f1:
        st.markdown("### How the 4-Step Flow Works")
        s1, s2, s3, s4 = st.columns(4)
        s1.info("**1. Upload**\n\nPDF, photo, or Excel read locally by AI.")
        s2.info("**2. Verify & File**\n\nPatient confirms values, folder & medicines.")
        s3.info("**3. OTP Consent**\n\nPhone OTP grants doctor access until midnight.")
        s4.info("**4. 1-Page Summary**\n\nDoctor sees 7-point summary + cited answers.")

    with f2:
        st.markdown("### 🚨 Quick Emergency Card")
        em_id = st.text_input("Enter Health ID", value=existing_patients[0] if existing_patients else "P001", key="home_em_id")
        if st.button("Preview Emergency Card", use_container_width=True):
            _render_emergency_card(em_id.strip() or "P001")

# ==============================================================================
# PORTAL 1: PATIENT PORTAL
# ==============================================================================
elif role == "👤 Patient Portal":
    if "auth_patient_id" not in st.session_state:
        st.session_state["auth_patient_id"] = ""
    if "auth_family_profiles" not in st.session_state:
        st.session_state["auth_family_profiles"] = []

    if not st.session_state["auth_patient_id"]:
        _render_page_header(
            T["patient_title"],
            "Sign in with your Health ID and PIN/Password to access your private health locker.",
            ["🔒 PIN-Protected", "👤 Private Health Locker"],
        )
        auth_tab, reg_tab = st.tabs(["🔑 Sign In", "🆕 Create New Profile"])

        with auth_tab:
            login_mode = st.radio("Sign In By", ["Patient ID", "Family Phone Number"], horizontal=True)
            with st.form("patient_login_form"):
                if login_mode == "Family Phone Number":
                    phone_input = st.text_input("Registered Phone Number", placeholder="e.g. 9876543210").strip()
                    pid_input = ""
                else:
                    pid_input = st.text_input("Health ID", placeholder="e.g. P001").strip()
                    phone_input = ""
                pin_input = st.text_input("PIN / Password", type="password")
                login_submitted = st.form_submit_button("Sign In", type="primary")

            if login_submitted:
                if login_mode == "Family Phone Number":
                    matches = authenticate_family_phone(phone_input, pin_input) if phone_input and pin_input else []
                    if matches:
                        st.session_state["auth_family_profiles"] = matches
                        st.session_state["auth_patient_id"] = matches[0]["patient_id"]
                        st.rerun()
                    else:
                        st.error("Invalid phone number or PIN/Password.")
                else:
                    if not pid_input:
                        st.error("Please enter your Health ID.")
                    elif not patient_exists(pid_input):
                        st.error("Health ID not found. Use the 'Create New Profile' tab to register.")
                    elif not has_patient_pin(pid_input):
                        st.warning("This legacy profile has no PIN yet. Set a PIN below to secure and open it.")
                        st.session_state["pending_pin_setup_id"] = pid_input
                    elif verify_patient_pin(pid_input, pin_input):
                        st.session_state["auth_family_profiles"] = []
                        st.session_state["auth_patient_id"] = pid_input
                        st.rerun()
                    else:
                        st.error("Incorrect Health ID or PIN/Password.")

            if st.session_state.get("pending_pin_setup_id"):
                setup_pid = st.session_state["pending_pin_setup_id"]
                with st.form("legacy_pin_setup_form"):
                    st.info(f"Setting initial PIN for **{setup_pid}**")
                    new_p1 = st.text_input("New PIN / Password (min 4 characters)", type="password")
                    new_p2 = st.text_input("Confirm PIN / Password", type="password")
                    if st.form_submit_button("Save PIN & Sign In"):
                        if len(new_p1) < 4:
                            st.error("PIN/Password must be at least 4 characters.")
                        elif new_p1 != new_p2:
                            st.error("PIN/Passwords do not match.")
                        else:
                            set_patient_pin(setup_pid, new_p1)
                            st.session_state.pop("pending_pin_setup_id", None)
                            st.session_state["auth_family_profiles"] = []
                            st.session_state["auth_patient_id"] = setup_pid
                            st.rerun()

        with reg_tab:
            suggested_id = f"P{len(existing_patients) + 1:03d}"
            with st.form("patient_register_form"):
                new_pid = st.text_input("Choose Health ID", value=suggested_id).strip()
                new_name = st.text_input("Full Name").strip()
                new_phone = st.text_input("Phone Number (optional, for family login)").strip()
                reg_pin = st.text_input("Create PIN / Password (min 4 characters)", type="password")
                reg_pin_confirm = st.text_input("Confirm PIN / Password", type="password")
                reg_submitted = st.form_submit_button("Create Profile", type="primary")

            if reg_submitted:
                if not new_pid:
                    st.error("Health ID is required.")
                elif patient_exists(new_pid):
                    st.error(f"Health ID '{new_pid}' already exists. Please sign in or choose another ID.")
                elif len(reg_pin) < 4:
                    st.error("PIN/Password must be at least 4 characters.")
                elif reg_pin != reg_pin_confirm:
                    st.error("PIN/Passwords do not match.")
                else:
                    upsert_patient_profile(
                        patient_id=new_pid,
                        patient_name=new_name or new_pid,
                        abha_id="",
                        blood_group="Unknown",
                        allergies="None reported",
                        current_meds="None reported",
                        phone_number=new_phone,
                    )
                    set_patient_pin(new_pid, reg_pin)
                    st.session_state["auth_family_profiles"] = []
                    st.session_state["auth_patient_id"] = new_pid
                    st.rerun()

        st.stop()

    st.sidebar.markdown("### Patient & Family Session")
    family_matches = st.session_state.get("auth_family_profiles", [])
    if len(family_matches) > 1:
        fam_options = {f"{m['patient_name']} ({m['patient_id']})": m["patient_id"] for m in family_matches}
        chosen_label = st.sidebar.selectbox("Switch Family Profile", list(fam_options.keys()))
        patient_id = fam_options[chosen_label]
        st.session_state["auth_patient_id"] = patient_id
    else:
        patient_id = st.session_state["auth_patient_id"]

    st.sidebar.success(f"🔓 Signed in: **{patient_id}**")
    if st.sidebar.button("🚪 Sign Out", use_container_width=True):
        st.session_state["auth_patient_id"] = ""
        st.session_state["auth_family_profiles"] = []
        st.session_state.pop("pending_pin_setup_id", None)
        st.rerun()

    profile = get_patient_profile(patient_id)
    active_meds = get_medicines(patient_id, active_only=True)
    stopped_meds = get_medicines(patient_id, active_only=False)
    records = get_timeline(patient_id)
    alerts = get_health_alerts(patient_id)

    _render_page_header(
        T["patient_title"],
        "Your personal digital health locker — upload reports, track medicines, and control doctor access.",
        [f"🆔 Health ID: {patient_id}", f"👤 {profile['patient_name']}", f"🩸 {profile['blood_group']}", "🔒 Consent-Gated"],
    )

    # Dangerous value alerts & in-app medicine reminders
    for a in alerts[:3]:
        if a["level"] == "danger":
            st.error(f"🚨 {a['message']}")
        else:
            st.warning(f"⚠️ {a['message']}")

    tabs = st.tabs(
        [
            T["overview_tab"],
            T["upload_tab"],
            T["folders_tab"],
            T["meds_tab"],
            T["helper_tab"],
            T["consent_tab"],
            T["qr_tab"],
        ]
    )
    t_overview, t_upload, t_folders, t_meds, t_helper, t_consent, t_qr = tabs

    # --- Tab 1: Overview & Profile ---
    with t_overview:
        st.subheader("At a Glance")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Blood Group", profile["blood_group"])
        c2.metric("Active Medicines", len(active_meds))
        c3.metric("Total Reports", len(records))
        c4.metric("Allergies", "Yes" if profile["allergies"] not in ("", "None reported") else "None")

        col_a, col_b = st.columns(2)
        col_a.info(f"**Long-Term Illnesses:** {profile.get('chronic_conditions', 'None reported')}")
        col_b.info(f"**Past Operations:** {profile.get('past_operations', 'None reported')}")

        if active_meds:
            st.success(
                "⏰ **Medicine Reminders:** "
                + " | ".join(f"{m['name']} ({m['dose']} {m['timing']})".strip() for m in active_meds)
            )

        st.divider()
        st.subheader("Edit Patient Profile & Family Link")
        bg_options = ["Unknown", "A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"]
        current_bg = profile["blood_group"] if profile["blood_group"] in bg_options else "Unknown"

        with st.form("profile_form"):
            r1c1, r1c2, r1c3 = st.columns(3)
            p_name = r1c1.text_input("Full Name", value=profile["patient_name"])
            p_age = r1c2.text_input("Age", value=profile.get("age", ""))
            p_phone = r1c3.text_input("Family Phone Number", value=profile.get("phone_number", ""))

            r2c1, r2c2 = st.columns(2)
            abha_id = r2c1.text_input(
                "ABHA Health ID (Optional)", value=profile["abha_id"], placeholder="12-3456-7890-1234"
            )
            blood_group = r2c2.selectbox("Blood Group", bg_options, index=bg_options.index(current_bg))
            if abha_id.strip():
                ok_abha, msg_abha = validate_abha_format(abha_id)
                (st.caption if ok_abha else st.warning)(f"ABHA Check: {msg_abha}")

            n1, n2, n3 = st.columns(3)
            ntfy_topic = n1.text_input(
                "Free Push Topic (ntfy.sh)",
                value=profile.get("ntfy_topic", ""),
                placeholder="e.g., health-p001-xyz",
            )
            telegram_chat = n2.text_input(
                "Telegram Chat ID (Optional)",
                value=profile.get("telegram_chat_id", ""),
                placeholder="e.g., 123456789",
            )
            p_email = n3.text_input(
                "Email for Free OTP (Optional)",
                value=profile.get("email", ""),
                placeholder="patient@example.com",
            )

            allergies = st.text_area("Known Allergies", value=profile["allergies"])
            chronic = st.text_area("Long-Term Conditions (Diabetes, BP, Thyroid, Asthma, etc.)", value=profile.get("chronic_conditions", "None reported"))
            operations = st.text_area("Past Operations & Hospital Admissions", value=profile.get("past_operations", "None reported"))

            if not senior_mode:
                r3c1, r3c2, r3c3 = st.columns(3)
                habits = r3c1.text_input("Habits (Optional)", value=profile.get("habits", ""))
                family_hist = r3c2.text_input("Family History (Optional)", value=profile.get("family_history", ""))
                repro = r3c3.text_input("Pregnancy / Menstrual Notes (Optional)", value=profile.get("reproductive_notes", ""))
            else:
                habits = profile.get("habits", "")
                family_hist = profile.get("family_history", "")
                repro = profile.get("reproductive_notes", "")

            photo_file = st.file_uploader("Profile Photo (for Hospital ID Check)", type=["png", "jpg", "jpeg"])
            current_meds = st.text_area("Other Medicine Notes", value=profile["current_meds"])

            if st.form_submit_button("Save Profile", type="primary"):
                saved_photo = ""
                if photo_file is not None:
                    p_path = PHOTO_DIR / f"{patient_id}_{photo_file.name}"
                    p_path.write_bytes(photo_file.getbuffer())
                    saved_photo = str(p_path)
                upsert_patient_profile(
                    patient_id,
                    p_name,
                    abha_id,
                    blood_group,
                    allergies,
                    current_meds,
                    phone_number=p_phone,
                    age=p_age,
                    photo_path=saved_photo,
                    chronic_conditions=chronic,
                    past_operations=operations,
                    habits=habits,
                    family_history=family_hist,
                    reproductive_notes=repro,
                    ntfy_topic=ntfy_topic,
                    telegram_chat_id=telegram_chat,
                    email=p_email,
                )
                st.success("Patient profile saved!")
                st.rerun()

        if st.button("Test ABDM Sandbox Connection"):
            ok_abdm, msg_abdm = get_abdm_sandbox_token()
            if ok_abdm:
                st.success("Connected to ABDM Sandbox successfully!")
            else:
                st.info(msg_abdm)

    # --- Tab 2: Upload & Human Verification ---
    with t_upload:
        st.subheader("Upload Any Report, Prescription, or Excel Sheet")
        uploaded_file = st.file_uploader(
            "Choose PDF, camera photo, Excel (.xlsx/.xls), CSV, or text file",
            type=["pdf", "png", "jpg", "jpeg", "webp", "xlsx", "xls", "csv", "txt"],
        )

        if uploaded_file is not None and st.button("1. Read Report with AI", type="primary"):
            file_path = UPLOAD_DIR / f"{patient_id}_{uploaded_file.name}"
            file_path.write_bytes(uploaded_file.getbuffer())
            try:
                with st.spinner("Reading document locally..."):
                    raw_text = extract_text(str(file_path), model_name=model_name)
                with st.spinner("Extracting vitals, folder type & medicines with MedGemma..."):
                    meta = parse_metadata(raw_text, model_name=model_name)
                st.session_state["pending_upload"] = {
                    "patient_id": patient_id,
                    "file_name": uploaded_file.name,
                    "file_path": str(file_path),
                    "raw_text": raw_text,
                    "meta": meta,
                }
            except Exception as exc:
                st.error(f"Could not read file: {exc}")

        pending = st.session_state.get("pending_upload")
        if pending and pending.get("patient_id") == patient_id:
            meta = pending["meta"]
            suggested_folder = str(meta.get("report_type", "Medical Report"))
            st.info(
                f"AI suggests filing this under **{suggested_folder}** — is that correct? You can edit it below before saving."
            )

            existing_folders = get_folders(patient_id)
            folder_choices = list(dict.fromkeys([suggested_folder] + existing_folders + ["Custom..."]))

            with st.form("verify_report_form"):
                v_date = st.text_input("Report Date (YYYY-MM-DD)", value=str(meta.get("report_date", "Unknown")))
                f_sel = st.selectbox("Folder (Auto-filed by type)", options=folder_choices)
                f_custom = st.text_input("Or type a new Folder name (if 'Custom...' selected)", value="")
                v_doc = st.text_input("Doctor / Lab", value=str(meta.get("doctor_name", "Unknown")))
                v_sum = st.text_area("Summary", value=str(meta.get("summary", "")))
                v_raw = st.text_area("Extracted Report Text (Editable)", value=pending["raw_text"], height=140)

                c1, c2, c3, c4 = st.columns(4)
                v_fbs = c1.text_input("Fasting Sugar (mg/dL)", value="" if meta.get("fbs") is None else str(meta["fbs"]))
                v_hba1c = c2.text_input("HbA1c (%)", value="" if meta.get("hba1c") is None else str(meta["hba1c"]))
                v_sys = c3.text_input("BP Systolic", value="" if meta.get("bp_sys") is None else str(meta["bp_sys"]))
                v_dia = c4.text_input("BP Diastolic", value="" if meta.get("bp_dia") is None else str(meta["bp_dia"]))

                extracted_meds = meta.get("medicines") or []
                add_meds_confirm = False
                if extracted_meds:
                    st.markdown("**Medicines Found in Document:**")
                    for m in extracted_meds:
                        st.write(f"- {m.get('name')} | {m.get('dose', '')} | {m.get('timing', '')}")
                    add_meds_confirm = st.checkbox("Add these medicines to my Active Medicines list", value=True)

                if st.form_submit_button("2. Confirm & Save to My Locker", type="primary"):
                    chosen_folder = f_custom.strip() if f_sel == "Custom..." and f_custom.strip() else f_sel
                    verified_meta = {
                        "report_date": v_date.strip() or "Unknown",
                        "report_type": chosen_folder,
                        "doctor_name": v_doc.strip() or "Unknown",
                        "summary": v_sum.strip(),
                        "fbs": _safe_float(v_fbs),
                        "hba1c": _safe_float(v_hba1c),
                        "bp_sys": _safe_int(v_sys),
                        "bp_dia": _safe_int(v_dia),
                    }
                    rep_id = save_report(
                        patient_id,
                        profile["patient_name"],
                        pending["file_name"],
                        verified_meta,
                        v_raw,
                        file_path=pending["file_path"],
                        folder_name=chosen_folder,
                    )
                    chunks = add_to_chroma(rep_id, patient_id, pending["file_name"], verified_meta, v_raw)
                    if add_meds_confirm:
                        for m in extracted_meds:
                            if m.get("name"):
                                add_medicine(
                                    patient_id,
                                    m["name"],
                                    m.get("dose", ""),
                                    m.get("timing", ""),
                                    source_report_id=rep_id,
                                )
                    del st.session_state["pending_upload"]
                    st.success(f"Saved Report #{rep_id} in folder '{chosen_folder}' ({chunks} chunks indexed)!")
                    st.rerun()

    # --- Tab 3: Folders, Timeline & Graphs ---
    with t_folders:
        st.subheader("📁 Automatic Folders (Sorted by Date)")
        folders = get_folders(patient_id)
        if not folders:
            st.info("No folders yet. Upload a report to automatically create folders.")
        else:
            sel_folder = st.selectbox("Open Folder", ["All Reports"] + folders)
            shown = records if sel_folder == "All Reports" else [r for r in records if r["folder_name"] == sel_folder]
            for r in shown:
                with st.expander(f"[{r['report_date']}] {r['file_name']} — Folder: {r['folder_name']}"):
                    st.write(f"**Doctor / Lab:** {r['doctor_name']} | **Summary:** {r['summary']}")
                    new_folder = st.text_input("Move to folder", value=r["folder_name"], key=f"mv_{r['id']}")
                    if st.button("Move Report", key=f"btn_mv_{r['id']}"):
                        update_report_folder(r["id"], new_folder)
                        st.success(f"Moved to {new_folder}")
                        st.rerun()
                    st.text(r.get("raw_text") or "")

        st.divider()
        st.subheader("📈 My Sugar & Blood Pressure Trends")
        _render_graphs(records)

    # --- Tab 4: Medicines ---
    with t_meds:
        st.subheader("💊 Active Medicines")
        if st.button("🔔 Send Medicine Reminder Now (Free Push / Telegram)"):
            res_logs = run_reminders_once(patient_id)
            if res_logs:
                st.success(" | ".join(res_logs))
            else:
                st.info("Set a free ntfy.sh topic or Telegram Chat ID in Overview & Profile first.")
        if not active_meds:
            st.info("No active medicines recorded.")
        else:
            for m in active_meds:
                mc1, mc2 = st.columns([5, 1])
                mc1.markdown(
                    f"""
                    <div class="glass-card" style="padding:0.85rem 1.1rem; margin-bottom:0.5rem;">
                        <span class="step-badge" style="background:#0d9488; margin-bottom:0.2rem;">ACTIVE</span>
                        <div style="font-size:1.05rem; font-weight:700;">💊 {m['name']}</div>
                        <div style="opacity:0.85; font-size:0.9rem;">Dose: {m['dose'] or '-'} &nbsp;|&nbsp; Timing: {m['timing'] or '-'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if mc2.button("Turn Off", key=f"stop_{m['id']}", use_container_width=True):
                    toggle_medicine(m["id"], is_active=False)
                    st.rerun()

        with st.form("add_med_form"):
            st.markdown("**Add a Medicine Manually**")
            am1, am2, am3 = st.columns(3)
            m_name = am1.text_input("Medicine Name", placeholder="e.g., Metformin")
            m_dose = am2.text_input("Dose", placeholder="e.g., 500mg")
            m_time = am3.text_input("Timing", placeholder="e.g., Morning & Night after food")
            if st.form_submit_button("Add Medicine", type="primary") and m_name.strip():
                add_medicine(patient_id, m_name, m_dose, m_time)
                st.success(f"Added {m_name}")
                st.rerun()

        st.divider()
        st.subheader("🕘 Stopped Medicines History")
        if not stopped_meds:
            st.info("No stopped medicines yet.")
        else:
            for m in stopped_meds:
                sc1, sc2 = st.columns([5, 1])
                sc1.markdown(
                    f"""
                    <div class="glass-card" style="padding:0.75rem 1.1rem; margin-bottom:0.5rem; opacity:0.85;">
                        <span class="step-badge" style="background:#64748b; margin-bottom:0.2rem;">STOPPED {m['stopped_at'] or 'Unknown'}</span>
                        <div style="font-weight:700;">{m['name']} ({m['dose'] or '-'})</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if sc2.button("Restart", key=f"start_{m['id']}", use_container_width=True):
                    toggle_medicine(m["id"], is_active=True)
                    st.rerun()

    # --- Tab 5: Patient Information Agent ---
    with t_helper:
        st.subheader("🗣️ Patient Information Agent")
        st.caption("Information only — never suggests treatments or changing medicines.")
        lang = st.selectbox("Choose Language", ["English", "Hindi", "Marathi", "Tamil", "Telugu", "Bengali"])

        st.markdown("**1. Ask About a Tablet or Report**")
        p_q = st.text_input("Ask a question", placeholder="e.g., What is Metformin for? Should I stop my tablet?")
        if st.button("Ask Information Agent", type="primary") and p_q.strip():
            meds_summary = ", ".join(f"{m['name']} ({m['dose']})" for m in active_meds)
            with st.spinner(f"Answering in {lang}..."):
                ans = answer_patient_question(patient_id, p_q, lang, meds_summary, model_name)
            st.markdown(ans)

        st.divider()
        st.markdown("**2. Explain a Specific Report in Simple Words**")
        if not records:
            st.info("Upload a report first.")
        else:
            choice = st.selectbox(
                "Choose a report",
                options=range(len(records)),
                format_func=lambda i: f"[{records[i]['report_date']}] {records[i]['folder_name']} — {records[i]['file_name']}",
            )
            if st.button("Explain Report"):
                with st.spinner(f"Translating & simplifying into {lang}..."):
                    explanation = explain_for_patient(records[choice].get("raw_text") or "", lang, model_name)
                st.markdown(explanation)

    # --- Tab 6: Consent & Audit Log ---
    with t_consent:
        st.subheader("Grant or Revoke Doctor Access (Daily Expiry at Midnight)")
        with st.form("consent_form"):
            doc_id = st.text_input("Doctor ID", value="DR001")
            doc_name = st.text_input("Doctor Name", value="Dr. A. Sharma")
            action_choice = st.radio("Permission", ["Grant Access (Today Only)", "Revoke Access"], horizontal=True)
            if st.form_submit_button("Update Permission", type="primary"):
                set_consent(patient_id, doc_id, doc_name, granted=(action_choice.startswith("Grant")))
                st.success(f"Updated permission for {doc_id} ({doc_name})")

        with st.form("verify_otp_form"):
            st.markdown("**Verify Hospital Counter OTP**")
            otp_doc = st.text_input("Doctor ID requesting access", value="DR001")
            otp_val = st.text_input("4-digit OTP", placeholder="1234")
            if st.form_submit_button("Verify OTP & Grant Today's Access"):
                if verify_otp_consent(patient_id, otp_doc, otp_val):
                    st.success("OTP verified! Doctor access granted until midnight today.")
                else:
                    st.error("Invalid OTP code.")

        st.markdown("### Current Doctor Permissions")
        consents = get_patient_consents(patient_id)
        if consents:
            cdf = pd.DataFrame(consents)
            cdf["granted"] = cdf["granted"].map({1: "✅ Granted", 0: "❌ Revoked"})
            st.dataframe(cdf, use_container_width=True, hide_index=True)
        else:
            st.info("No doctors have been granted access yet.")

        st.markdown("### Privacy Audit Log")
        logs = get_audit_logs(patient_id)
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
        else:
            st.info("No doctor has accessed your records yet.")

    # --- Tab 7: Emergency & Printable Health Card ---
    with t_qr:
        st.subheader("Emergency Medical QR & Printable Health Card")
        qr_url = f"?emergency={patient_id}"
        meds_text = ", ".join(f"{m['name']} ({m['dose']})" for m in active_meds) or profile["current_meds"]
        qr_payload = (
            f"EMERGENCY HEALTH CARD\n"
            f"Link: {qr_url}\n"
            f"Patient: {profile['patient_name']} ({patient_id})\n"
            f"ABHA: {profile['abha_id'] or 'N/A'}\n"
            f"Blood Group: {profile['blood_group']}\n"
            f"Allergies: {profile['allergies']}\n"
            f"Key Meds: {meds_text}"
        )
        img = qrcode.make(qr_payload)
        buf = BytesIO()
        img.save(buf, format="PNG")
        col1, col2 = st.columns([1, 2])
        col1.image(buf.getvalue(), caption="Scan in Emergency (No-Login Card)", width=220)
        col2.code(qr_payload)
        col2.markdown(f"[Open No-Login Emergency Card View]({qr_url})")

        st.divider()
        st.markdown("### 🪪 Printable Health Card (For Patients Without a Phone)")
        card_html = f"""
        <div style="border:2px solid #2563eb; border-radius:10px; padding:16px; max-width:420px; background:#f8fafc;">
            <h3 style="margin:0 0 8px 0; color:#1e3a8a;">🩺 Smart Health ID Card</h3>
            <p style="margin:4px 0;"><strong>Health ID:</strong> {patient_id}</p>
            <p style="margin:4px 0;"><strong>Name:</strong> {profile['patient_name']} | <strong>Age:</strong> {profile.get('age') or 'N/A'}</p>
            <p style="margin:4px 0;"><strong>Blood Group:</strong> {profile['blood_group']}</p>
            <p style="margin:4px 0;"><strong>Allergies:</strong> {profile['allergies']}</p>
            <p style="margin:4px 0;"><strong>ABHA:</strong> {profile['abha_id'] or 'Not Linked'}</p>
        </div>
        """
        st.markdown(card_html, unsafe_allow_html=True)

# ==============================================================================
# PORTAL 2: HOSPITAL COUNTER & OPD QUEUE
# ==============================================================================
elif role == "🏥 Hospital Counter & OPD Queue":
    _render_page_header(
        "🏥 Case Paper Counter & Daily OPD Queue",
        "Verify patient consent via live phone OTP and assign today's Case Paper number.",
        ["📲 5-Min OTP Consent", "🎟️ Daily Case Paper Queue", "🌙 Auto-Expires at Midnight"],
    )

    c_doc_id = st.text_input("Doctor ID", value="DR001").strip() or "DR001"
    c_doc_name = st.text_input("Doctor Name", value="Dr. A. Sharma").strip() or "Dr. A. Sharma"
    c_pid = (
        st.selectbox("Select Patient Health ID", options=existing_patients)
        if existing_patients
        else st.text_input("Patient Health ID", value="P001").strip()
    )
    complaint = st.text_input("Today's Complaint", placeholder="e.g., High fever and cough for 2 days")

    b1, b2, b3 = st.columns(3)
    if b1.button("1. Request OTP Consent", type="primary"):
        p_prof = get_patient_profile(c_pid)
        phone = p_prof.get("phone_number", "")
        delivered: list[str] = []
        errors: list[str] = []
        st.session_state["otp_mode"] = "local"

        # Prefer Twilio Verify (works on Free Trial without error 572006)
        ok_tv, tv_info = send_twilio_verify_otp(phone)
        if ok_tv:
            st.session_state["otp_mode"] = "twilio_verify"
            delivered.append(tv_info)
        else:
            errors.append(tv_info)
            otp = create_otp_consent_request(c_pid, c_doc_id, c_doc_name)
            ok_sms, sms_info = send_sms_otp(phone, otp, c_pid, c_doc_id)
            if ok_sms:
                delivered.append(sms_info)
            else:
                errors.append(sms_info)

            channels = send_free_notification(
                title="Health Record OTP Consent",
                message=f"Your 4-digit OTP for Doctor {c_doc_id} ({c_doc_name}) is: {otp} (valid 5 min)",
                ntfy_topic=p_prof.get("ntfy_topic", ""),
                telegram_chat_id=p_prof.get("telegram_chat_id", ""),
            )
            for ch in channels:
                if "failed" in ch.lower():
                    errors.append(ch)
                else:
                    delivered.append(ch)

            if p_prof.get("email"):
                ok_em, info_em = send_email_otp(p_prof["email"], otp, c_pid, c_doc_id)
                if ok_em:
                    delivered.append(info_em)
                else:
                    errors.append(info_em)

        if delivered:
            st.success(f"OTP sent to patient (valid for 5 min): {', '.join(delivered)}")
        else:
            st.warning(f"No live OTP channel active ({'; '.join(errors)}). Demo OTP for local testing: **{otp}**")

    otp_entry = st.text_input("Enter OTP from Patient", key="counter_otp")
    if b2.button("2. Verify OTP & Add to Queue"):
        p_prof = get_patient_profile(c_pid)
        if st.session_state.get("otp_mode") == "twilio_verify":
            ok_ver, ver_msg = check_twilio_verify_otp(p_prof.get("phone_number", ""), otp_entry)
            if ok_ver:
                grant_consent_after_external_otp(c_pid, c_doc_id, c_doc_name)
                case_no = add_to_opd_queue(c_pid, c_doc_id, complaint)
                st.success(f"Twilio Verify approved! Added `{c_pid}` to queue as **Case Paper #{case_no}**.")
            else:
                st.error(f"OTP verification failed: {ver_msg}")
        elif verify_otp_consent(c_pid, c_doc_id, otp_entry):
            case_no = add_to_opd_queue(c_pid, c_doc_id, complaint)
            st.success(f"Consent granted until midnight! Added `{c_pid}` to queue as **Case Paper #{case_no}**.")
        else:
            st.error("Invalid or expired OTP. Please check the code.")

    if b3.button("Close OPD (End All Today's Consents)"):
        closed = expire_opd_consents(c_doc_id)
        st.warning(f"OPD closed for `{c_doc_id}`. Ended {closed} active consent(s).")

    st.divider()
    st.subheader(f"Today's Queue for {c_doc_id}")
    queue = get_opd_queue(c_doc_id)
    if queue:
        st.dataframe(
            pd.DataFrame(queue)[["case_paper_no", "patient_id", "patient_name", "complaint", "status"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No patients in today's queue yet.")

# ==============================================================================
# PORTAL 3: DOCTOR PORTAL (Consent-Gated)
# ==============================================================================
else:
    st.sidebar.markdown("### Doctor Login")
    doctor_id = st.sidebar.text_input("Your Doctor ID", value="DR001").strip() or "DR001"

    queue = get_opd_queue(doctor_id)
    if queue:
        st.sidebar.markdown("### Today's OPD Queue")
        q_labels = {
            f"#{q['case_paper_no']} {q.get('patient_name') or q['patient_id']} ({q['status']})": q["patient_id"]
            for q in queue
        }
        sel_q = st.sidebar.selectbox("Pick from Queue", list(q_labels.keys()))
        patient_id = q_labels[sel_q]
    elif existing_patients:
        patient_id = st.sidebar.selectbox("Select Health ID", options=existing_patients)
    else:
        patient_id = st.sidebar.text_input("Health ID", value="P001").strip() or "P001"

    _render_page_header(
        T["doctor_title"],
        "Consent-gated clinical workspace — AI assists, the doctor always makes the final decision.",
        [f"👨‍⚕️ Doctor: {doctor_id}", f"🆔 Patient: {patient_id}", f"🧠 {model_name}"],
    )

    if not check_consent(patient_id, doctor_id):
        st.error(f"🔒 **Access Denied:** Patient `{patient_id}` has no active consent for `{doctor_id}` today.")
        st.info("Use **🏥 Hospital Counter & OPD Queue** (OTP consent) or **Patient Portal → Consent** to grant today's access.")
        st.stop()

    audit_key = f"logged_{patient_id}_{doctor_id}"
    if not st.session_state.get(audit_key):
        log_access(patient_id, doctor_id, "Viewed patient medical records")
        st.session_state[audit_key] = True

    profile = get_patient_profile(patient_id)
    records = get_timeline(patient_id)
    active_meds = get_medicines(patient_id, active_only=True)
    stopped_meds = get_medicines(patient_id, active_only=False)

    # Step 4: Identity Check Banner
    id_c1, id_c2 = st.columns([3, 1])
    id_c1.success(
        f"🔓 Consent verified (expires midnight) | **Identity Check:** {profile['patient_name']} | "
        f"Age: {profile.get('age') or 'N/A'} | Blood Group: {profile['blood_group']}"
    )
    if profile.get("photo_path") and Path(profile["photo_path"]).exists():
        id_c2.image(profile["photo_path"], width=80, caption="Patient Photo")

    st.warning("⚠️ **Note:** This view only covers uploaded records; the patient's history may be incomplete.")

    d_summary, d_timeline, d_graphs, d_safety, d_qa = st.tabs(
        [
            "📋 1-Page Summary",
            "📅 Timeline & Originals",
            "📈 Health Graphs",
            "⚠️ Medicine Safety Alerts",
            "💬 Ask AI (RAG)",
        ]
    )

    # --- Tab 1: 7-Point 1-Page Summary ---
    with d_summary:
        st.subheader(f"1-Page Clinical Summary — {profile['patient_name']} ({patient_id})")
        c1, c2, c3 = st.columns(3)
        c1.metric("Blood Group", profile["blood_group"])
        c2.metric("Allergies", profile["allergies"])
        c3.metric("Total Reports", len(records))

        todays_complaint = st.text_input("Today's Complaint (for summary context)", value="")
        if not records and not active_meds:
            st.info("No reports uploaded by this patient yet.")
        elif st.button("Generate 7-Point 1-Page Summary", type="primary"):
            with st.spinner("MedGemma 1.5 4B is generating the 7-point clinical summary..."):
                summary_md = generate_clinical_summary(
                    profile,
                    records,
                    model_name,
                    active_meds=active_meds,
                    stopped_meds=stopped_meds,
                    todays_complaint=todays_complaint,
                )
            st.markdown(summary_md)

    # --- Tab 2: Timeline & Original Reports ---
    with d_timeline:
        st.subheader("Chronological History & Original Files")
        if not records:
            st.info("No reports available.")
        else:
            df = pd.DataFrame(records)[["report_date", "folder_name", "doctor_name", "summary", "file_name"]]
            df.columns = ["Date", "Folder", "Doctor / Lab", "Summary", "File"]
            st.dataframe(df, use_container_width=True, hide_index=True)

            for r in records:
                with st.expander(f"[{r['report_date']}] {r['folder_name']} — {r['file_name']}"):
                    st.write(f"**Doctor / Lab:** {r['doctor_name']} | **Summary:** {r['summary']}")
                    raw_fpath = (r.get("file_path") or "").strip()
                    fpath = Path(raw_fpath) if raw_fpath else None
                    if not (fpath and fpath.is_file()):
                        fallback = UPLOAD_DIR / f"{patient_id}_{r['file_name']}"
                        if fallback.is_file():
                            fpath = fallback
                    if fpath and fpath.is_file():
                        if fpath.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                            st.image(str(fpath), caption=r["file_name"], width=420)
                        else:
                            st.download_button(
                                f"Download Original ({r['file_name']})",
                                data=fpath.read_bytes(),
                                file_name=r["file_name"],
                                key=f"dl_{r['id']}",
                            )
                    st.text(r.get("raw_text") or "")

    # --- Tab 3: Health Graphs ---
    with d_graphs:
        st.subheader("Blood Sugar & Blood Pressure Trends")
        _render_graphs(records)

    # --- Tab 4: Medicine Safety Alerts ---
    with d_safety:
        st.subheader("Medicine & Allergy Safety Checker")
        meds_display = ", ".join(f"{m['name']} ({m['dose']})" for m in active_meds) or profile["current_meds"]
        st.write(f"**Known Allergies:** `{profile['allergies']}`")
        st.write(f"**Active Medicines:** `{meds_display}`")
        proposed = st.text_input(
            "Enter new medicine(s) you plan to prescribe",
            placeholder="e.g., Amoxicillin 500mg, Metformin 500mg",
        )
        if st.button("Check Safety", type="primary") and proposed.strip():
            with st.spinner("Checking for clashes, duplicates & allergies..."):
                alert_md = check_medicine_safety(profile, records, proposed, model_name)
            st.markdown(alert_md)

    # --- Tab 5: Ask AI (RAG Q&A) ---
    with d_qa:
        st.subheader(f"Ask Questions About {patient_id}")
        question = st.text_input("Example: Show this patient's sugar history.")
        if st.button("Ask MedGemma", type="primary") and question.strip():
            with st.spinner("Searching ChromaDB & generating cited answer..."):
                answer, sources = answer_doctor_question(patient_id, question, model_name)
            st.markdown("### Answer")
            st.markdown(answer)
            if sources:
                with st.expander("Cited Report Excerpts"):
                    for i, src in enumerate(sources, start=1):
                        meta = src["metadata"]
                        st.markdown(
                            f"**Source {i}:** `{meta.get('report_date')}` | "
                            f"`{meta.get('report_type')}` | `{meta.get('file_name')}`"
                        )
                        st.caption(src["text"])
