# -*- coding: utf-8 -*-
from flask import Flask, render_template, request, jsonify, Response
from agents import run_triage_simulation, get_sample_cases
from dotenv import load_dotenv
import os
import json
import uuid
from datetime import datetime

load_dotenv()

app = Flask(__name__)

# In-memory session history (resets on server restart — fine for SIWES demo)
session_history = []


@app.route("/")
def index():
    sample_cases = get_sample_cases()
    return render_template("index.html", sample_cases=sample_cases)


@app.route("/triage", methods=["POST"])
def triage():
    data = request.get_json()
    complaint = data.get("complaint", "").strip()
    patient_info = {
        "name": data.get("name", "").strip(),
        "age": data.get("age", "").strip(),
        "gender": data.get("gender", "").strip()
    }

    if not complaint:
        return jsonify({"error": "Please enter a patient complaint."}), 400
    if len(complaint) < 5:
        return jsonify({"error": "Complaint is too short. Please describe symptoms."}), 400

    try:
        result = run_triage_simulation(complaint, patient_info)

        # Save to history
        record = {
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "date": datetime.now().strftime("%d %b %Y"),
            "complaint": complaint,
            "patient_info": patient_info,
            "triage_level": result["triage_level"],
            "conversation": result["conversation"]
        }
        session_history.insert(0, record)
        if len(session_history) > 20:
            session_history.pop()

        result["record_id"] = record["id"]
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Agent error: {str(e)}"}), 500


@app.route("/history")
def history():
    return jsonify(session_history)


@app.route("/history/<record_id>")
def get_record(record_id):
    record = next((r for r in session_history if r["id"] == record_id), None)
    if not record:
        return jsonify({"error": "Record not found"}), 404
    return jsonify(record)


@app.route("/export/<record_id>")
def export_pdf(record_id):
    """Return a printable HTML page for the record (browser prints to PDF)."""
    record = next((r for r in session_history if r["id"] == record_id), None)
    if not record:
        return "Record not found", 404
    return render_template("report.html", record=record)


@app.route("/samples")
def samples():
    return jsonify(get_sample_cases())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
