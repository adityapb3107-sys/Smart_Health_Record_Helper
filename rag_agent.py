from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from db_manager import search_chroma

DEFAULT_MODEL = "thiagomoraes/medgemma-1.5-4b-it:Q4_K_M"


def _get_llm(model_name: str) -> ChatOllama:
    return ChatOllama(
        model=model_name,
        temperature=0.1,
        num_ctx=4096,
    )


def generate_clinical_summary(
    profile: dict,
    timeline_records: list[dict],
    model_name: str = DEFAULT_MODEL,
    active_meds: list[dict] | None = None,
    stopped_meds: list[dict] | None = None,
    todays_complaint: str = "",
) -> str:
    """Agent 2: Arrange history into the 7-point 1-page clinical summary with source citations."""
    if not timeline_records and not active_meds and not stopped_meds:
        return "No medical records found for this patient yet."

    records_text = "\n\n".join(
        f"[{r['report_date']}] {r['report_type']} (Doctor/Lab: {r['doctor_name']} | File: {r['file_name']})\n"
        f"Summary: {r['summary']}\n"
        f"Details: {(r.get('raw_text') or '')[:500]}"
        for r in timeline_records[-10:]
    ) or "No uploaded reports yet."

    active_meds_str = (
        "; ".join(f"{m['name']} ({m.get('dose', '')} {m.get('timing', '')})".strip() for m in active_meds)
        if active_meds
        else profile.get("current_meds", "None reported")
    )
    stopped_meds_str = (
        "; ".join(f"{m['name']} (stopped {m.get('stopped_at', 'unknown')})" for m in stopped_meds)
        if stopped_meds
        else "None recorded"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a clinical assistant helping a doctor quickly review a patient's history. "
                "Be medical, precise, concise, and cite the report date/file name for each finding. "
                "If information for a section is not in the uploaded records, explicitly state 'Not recorded in uploaded files'. "
                "Never invent values or prescribe treatments.",
            ),
            (
                "human",
                "Patient Profile:\n"
                "- Name: {name} | ID: {pid} | Age: {age} | Blood Group: {blood}\n"
                "- Known Allergies: {allergies}\n"
                "- Active Medicines: {active_meds}\n"
                "- Past / Stopped Medicines: {stopped_meds}\n"
                "- Long-term Conditions: {chronic}\n"
                "- Past Operations / Admissions: {operations}\n"
                "- Habits: {habits} | Family History: {family} | Pregnancy/Menstrual Notes: {repro}\n"
                "- Today's Complaint: {complaint}\n\n"
                "Chronological Reports:\n{records}\n\n"
                "Write a clean 1-page summary in this EXACT 7-point order:\n"
                "1. **Allergies and Current Medicines (including possible clashes)**\n"
                "2. **Today's Complaint and Connected Past Problems**\n"
                "3. **Long-Term Conditions** (diabetes, BP, thyroid, heart, kidney, asthma, etc.)\n"
                "4. **Past Medicines and Any Side Effects**\n"
                "5. **Test Reports and How Values Have Changed** (with source dates/files)\n"
                "6. **Past Operations and Hospital Admissions**\n"
                "7. **Habits, Family History, and Pregnancy/Menstrual Details**\n\n"
                "End with: '*Note: This summary only covers uploaded records; patient history may be incomplete. AI helper only.*'",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke(
        {
            "name": profile.get("patient_name", ""),
            "pid": profile.get("patient_id", ""),
            "age": profile.get("age") or "Unknown",
            "blood": profile.get("blood_group", "Unknown"),
            "allergies": profile.get("allergies", "None reported"),
            "active_meds": active_meds_str,
            "stopped_meds": stopped_meds_str,
            "chronic": profile.get("chronic_conditions", "None reported"),
            "operations": profile.get("past_operations", "None reported"),
            "habits": profile.get("habits") or "Not recorded",
            "family": profile.get("family_history") or "Not recorded",
            "repro": profile.get("reproductive_notes") or "Not applicable / Not recorded",
            "complaint": todays_complaint or "Not specified",
            "records": records_text,
        }
    )
    return res.content


def check_medicine_safety(
    profile: dict,
    timeline_records: list[dict],
    proposed_meds: str,
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Agent 3: Check for drug clashes, duplicate medicines, or allergy conflicts."""
    recent_context = "\n".join(
        f"[{r['report_date']}] {r['report_type']}: {r['summary']}"
        for r in timeline_records[-5:]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a medication safety checker assisting a doctor. "
                "Check strictly for: (1) Allergy conflicts, (2) Duplicate medicines, "
                "(3) Drug-drug interactions. Be clear and concise. The doctor makes the final decision.",
            ),
            (
                "human",
                "Patient Allergies: {allergies}\n"
                "Current Medications: {current_meds}\n"
                "Recent History:\n{history}\n\n"
                "New / Proposed Medications to Check: {proposed}\n\n"
                "Provide a structured safety check with ⚠️ Warnings (if any) or ✅ No obvious conflicts found.",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke(
        {
            "allergies": profile.get("allergies", "None reported"),
            "current_meds": profile.get("current_meds", "None reported"),
            "history": recent_context or "No prior reports.",
            "proposed": proposed_meds,
        }
    )
    return res.content


def answer_doctor_question(
    patient_id: str, question: str, model_name: str = DEFAULT_MODEL
) -> tuple[str, list[dict]]:
    """Agent 4: Answer doctor's question using ChromaDB RAG with report citations."""
    matches = search_chroma(patient_id=patient_id, query=question, k=4)
    if not matches:
        return (
            "I could not find any relevant records for this patient to answer that question.",
            [],
        )

    context_text = "\n\n".join(
        f"[Source {i} | Date: {m['metadata'].get('report_date')} | Type: {m['metadata'].get('report_type')} | File: {m['metadata'].get('file_name')}]\n"
        f"{m['text']}"
        for i, m in enumerate(matches, start=1)
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a medical record Q&A assistant. Answer using ONLY the provided "
                "patient report excerpts. Always cite the report date and file name.",
            ),
            (
                "human",
                "Patient Record Excerpts:\n{context}\n\nDoctor's Question: {question}",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke({"context": context_text, "question": question})
    return res.content, matches


def explain_for_patient(
    raw_text: str, language: str = "English", model_name: str = DEFAULT_MODEL
) -> str:
    """Patient Helper: Explain a confusing medical report in simple everyday words."""
    if not raw_text or not raw_text.strip():
        return "No readable text found in this report to explain."

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a friendly patient information assistant. Explain medical reports in very simple, "
                "calm, everyday words in the requested language. "
                "STRICT RULE: Give information ONLY, NEVER suggest treatments, diagnoses, or changing/stopping medicines. "
                "If a value looks dangerously high or low, tell the patient to see a doctor soon without suggesting treatment.",
            ),
            (
                "human",
                "Language: {language}\n\n"
                "Explain what this medical report means in simple points:\n{report_text}",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke({"language": language, "report_text": raw_text[:2500]})
    return res.content


def answer_patient_question(
    patient_id: str,
    question: str,
    language: str = "English",
    medicines_text: str = "",
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Patient Information Agent: Answer questions about tablets/reports with strict safety rules."""
    matches = search_chroma(patient_id=patient_id, query=question, k=4)
    context_text = "\n\n".join(
        f"[{m['metadata'].get('report_date')} | {m['metadata'].get('report_type')}]\n{m['text']}"
        for m in matches
    ) or "No uploaded report excerpts matched."

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a patient health information agent. Answer in simple, calm words in {language}. "
                "STRICT SAFETY RULES:\n"
                "1. Give information ONLY (what a tablet is generally for, or what a report term means).\n"
                "2. NEVER give treatment suggestions or tell the patient to start, stop, or change a dose.\n"
                "3. If the patient asks whether to stop/change/take a tablet, clearly reply that their doctor decides.\n"
                "4. If the question mentions a dangerous lab/BP value, advise seeing a doctor soon without suggesting treatment.",
            ),
            (
                "human",
                "Patient's Recorded Medicines: {medicines}\n\n"
                "Relevant Report Excerpts:\n{context}\n\n"
                "Patient's Question: {question}",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke(
        {
            "language": language,
            "medicines": medicines_text or "None recorded",
            "context": context_text,
            "question": question,
        }
    )
    return res.content