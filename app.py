import os
import io
from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document
from pydantic import BaseModel, Field
from google import genai

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)

# Structured output schema matching index.html
class ResumeAnalysis(BaseModel):
    matchScore: int = Field(description="Match score from 0 to 100")
    matchedSkills: list[str] = Field(description="Key skills found in the resume relevant to the role")
    skillGaps: list[str] = Field(description="Important missing skills required for the target role")
    suggestions: list[str] = Field(description="Specific, actionable improvements for the resume")
    summary: str = Field(description="Concise 2-3 sentence overall assessment")


def get_api_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        return None
    return key


def extract_text_from_file(file_storage):
    filename = (file_storage.filename or "").lower()
    raw_bytes = file_storage.read()

    if filename.endswith(".txt"):
        return raw_bytes.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    if filename.endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        return "\n".join(p.text for p in doc.paragraphs).strip()

    raise ValueError("Unsupported file type. Please upload PDF, TXT, or DOCX.")


def generate_demo_analysis(job_role):
    role_lower = job_role.lower()
    role_gaps = {
        "software": ["TypeScript", "System Design", "Docker / CI-CD", "Unit Testing"],
        "machine learning": ["PyTorch", "Model Deployment", "MLOps", "SQL"],
        "data": ["SQL", "Statistical Modeling", "Data Visualization", "Cloud Warehouses"],
        "product": ["Roadmapping", "A/B Testing", "SQL Analytics", "User Research"],
    }
    gaps = next(
        (v for k, v in role_gaps.items() if k in role_lower),
        ["Role-specific tools", "Quantified project impact", "Relevant certifications"],
    )
    return {
        "matchScore": 68,
        "matchedSkills": ["Communication", "Problem Solving", "Teamwork", "Git & Version Control"],
        "skillGaps": gaps,
        "suggestions": [
            'Quantify your achievements with metrics (e.g., "reduced load time by 35%").',
            "Mirror exact technical keywords from the target job description.",
            "Move your strongest projects and technical skills to the top half of page 1.",
            "Use strong action verbs at the start of every bullet point.",
        ],
        "summary": (
            f'Demo analysis for "{job_role}". Add your GEMINI_API_KEY in the .env file '
            "and restart app.py to run real AI-powered analysis."
        ),
    }


@app.route("/")
def serve_index():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), "index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({"configured": bool(get_api_key()), "model": "gemini-3.5-flash-lite"})


@app.route("/api/analyze", methods=["POST"])
def analyze_resume():
    job_role = (request.form.get("job_role") or "").strip()
    resume_text = (request.form.get("resume_text") or "").strip()
    uploaded_file = request.files.get("resume_file")

    if not job_role:
        return jsonify({"error": "Target job role is required."}), 400

    try:
        if uploaded_file and uploaded_file.filename:
            resume_text = extract_text_from_file(uploaded_file)

        if not resume_text:
            return jsonify({"error": "Could not extract text from the resume."}), 400

        api_key = get_api_key()
        if not api_key:
            return jsonify(generate_demo_analysis(job_role))

        client = genai.Client(api_key=api_key)
        prompt = f"""You are an expert technical recruiter and ATS specialist.
Analyze the following resume against the target job role: "{job_role}".
Be strict, realistic, and specific.

Resume:
{resume_text}
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config={
                "temperature": 0.3,
                "response_mime_type": "application/json",
                "response_schema": ResumeAnalysis,
            },
        )

        result = ResumeAnalysis.model_validate_json(response.text)
        data = result.model_dump()
        data["matchScore"] = max(0, min(100, int(data["matchScore"])))
        return jsonify(data)

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
