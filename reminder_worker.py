"""
Standalone background worker for free medicine reminders & health alerts.
Run manually or schedule with Windows Task Scheduler:
    .venv\\Scripts\\python.exe reminder_worker.py
"""

from db_manager import (
    get_all_patients,
    get_health_alerts,
    get_medicines,
    get_patient_profile,
    init_db,
)
from external_services import send_free_notification


def run_reminders_once(target_patient_id: str | None = None) -> list[str]:
    """Send active medicine reminders and dangerous-value alerts for patients."""
    init_db()
    patient_ids = [target_patient_id] if target_patient_id else get_all_patients()
    logs: list[str] = []

    for pid in patient_ids:
        profile = get_patient_profile(pid)
        ntfy_topic = profile.get("ntfy_topic", "")
        tg_chat = profile.get("telegram_chat_id", "")
        if not ntfy_topic and not tg_chat:
            continue

        meds = get_medicines(pid, active_only=True)
        if meds:
            med_lines = "\n".join(
                f"- {m['name']} | {m.get('dose', '')} | {m.get('timing', '')}".strip(" |")
                for m in meds
            )
            res = send_free_notification(
                title=f"Medicine Reminder ({profile['patient_name']})",
                message=f"Active medicines:\n{med_lines}",
                ntfy_topic=ntfy_topic,
                telegram_chat_id=tg_chat,
            )
            logs.append(f"{pid} (meds): {', '.join(res) or 'no channel'}")

        alerts = get_health_alerts(pid)
        if alerts:
            res = send_free_notification(
                title=f"Health Alert ({profile['patient_name']})",
                message=alerts[0]["message"],
                ntfy_topic=ntfy_topic,
                telegram_chat_id=tg_chat,
            )
            logs.append(f"{pid} (alert): {', '.join(res) or 'no channel'}")

    return logs


if __name__ == "__main__":
    results = run_reminders_once()
    if not results:
        print("No patients have ntfy_topic or telegram_chat_id configured.")
    else:
        for line in results:
            print(line)
