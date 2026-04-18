# -*- coding: utf-8 -*-
import json
import os
from groq import Groq

# Load dataset
with open("dataset.json", "r", encoding="utf-8") as f:
    DATASET = json.load(f)

AGENTS = {agent["id"]: agent for agent in DATASET["agents"]}


def get_client():
    return Groq(api_key=os.environ.get("GROQ_API_KEY"))


def extract_triage_level(text: str) -> str:
    """Extract triage level (HIGH/MEDIUM/LOW) from nurse message."""
    text_upper = text.upper()
    for level in ["HIGH", "MEDIUM", "LOW"]:
        if level in text_upper:
            return level
    return "UNKNOWN"


def call_agent(agent_id: str, message: str) -> str:
    """Send a message to a specific agent and get its response."""
    agent = AGENTS[agent_id]
    response = get_client().chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": agent["system_prompt"]},
            {"role": "user", "content": message}
        ],
        max_tokens=350,
        temperature=0.7
    )
    return response.choices[0].message.content


def run_triage_simulation(patient_complaint: str, patient_info: dict = None) -> dict:
    """
    Run the full multi-agent triage simulation.
    patient_info: optional dict with name, age, gender
    """
    conversation = []

    # Build patient context string
    patient_context = ""
    if patient_info:
        parts = []
        if patient_info.get("name", "").strip():
            parts.append(f"Name: {patient_info['name'].strip()}")
        if patient_info.get("age", "").strip():
            parts.append(f"Age: {patient_info['age'].strip()}")
        if patient_info.get("gender", "").strip():
            parts.append(f"Gender: {patient_info['gender'].strip()}")
        if parts:
            patient_context = " | ".join(parts) + ". "

    # --- STEP 1: Receptionist ---
    receptionist_prompt = (
        f"A patient has just walked in. {patient_context}"
        f"Their complaint is: '{patient_complaint}'. "
        f"Greet them by name if provided, acknowledge their complaint, "
        f"and let them know you are forwarding their information to the nurse."
    )
    receptionist_reply = call_agent("receptionist", receptionist_prompt)
    conversation.append({
        "agent_id": "receptionist",
        "agent_name": AGENTS["receptionist"]["name"],
        "emoji": AGENTS["receptionist"]["emoji"],
        "message": receptionist_reply,
        "step": 1,
        "label": "Patient Check-In",
        "triage_level": None
    })

    # --- STEP 2: Nurse ---
    nurse_prompt = (
        f"The receptionist has forwarded the following patient case. "
        f"{patient_context}"
        f"Patient complaint: '{patient_complaint}'. "
        f"Receptionist note: '{receptionist_reply}'. "
        f"Assess urgency, note relevant observations, clearly state the triage level "
        f"as one of: TRIAGE LEVEL: LOW, TRIAGE LEVEL: MEDIUM, or TRIAGE LEVEL: HIGH. "
        f"Then forward your report to the doctor."
    )
    nurse_reply = call_agent("nurse", nurse_prompt)
    triage_level = extract_triage_level(nurse_reply)
    conversation.append({
        "agent_id": "nurse",
        "agent_name": AGENTS["nurse"]["name"],
        "emoji": AGENTS["nurse"]["emoji"],
        "message": nurse_reply,
        "step": 2,
        "label": "Nurse Triage Assessment",
        "triage_level": triage_level
    })

    # --- STEP 3: Doctor ---
    doctor_prompt = (
        f"You have received the following triage report from Nurse Emeka. "
        f"{patient_context}"
        f"Original complaint: '{patient_complaint}'. "
        f"Triage level assigned: {triage_level}. "
        f"Nurse assessment: '{nurse_reply}'. "
        f"Provide your diagnosis and treatment recommendation."
    )
    doctor_reply = call_agent("doctor", doctor_prompt)
    conversation.append({
        "agent_id": "doctor",
        "agent_name": AGENTS["doctor"]["name"],
        "emoji": AGENTS["doctor"]["emoji"],
        "message": doctor_reply,
        "step": 3,
        "label": "Doctor Diagnosis",
        "triage_level": triage_level
    })

    return {
        "patient_complaint": patient_complaint,
        "patient_info": patient_info or {},
        "triage_level": triage_level,
        "conversation": conversation,
        "total_steps": len(conversation)
    }


def get_sample_cases():
    return DATASET["sample_cases"]
