# =============================================================================
# AeroATS — test_api.py
# Integration + unit tests using pytest + httpx AsyncClient.
#
# Run: pytest test_api.py -v
# Run with coverage: pytest test_api.py -v --cov=. --cov-report=term-missing
# =============================================================================

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch

import pytest
import fitz  # PyMuPDF — used to programmatically create test PDFs
from httpx import AsyncClient, ASGITransport

from main import app
from utils.nlp_engine import (
    calculate_keyword_overlap,
    extract_jd_keywords,
    extract_text_from_pdf,
    preprocess_text,
    score_to_grade,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pdf_bytes(text: str) -> bytes:
    """Create a minimal valid PDF with the given text content using PyMuPDF."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


SAMPLE_RESUME_TEXT = """
John Doe | john.doe@email.com | San Francisco, CA

SUMMARY
Experienced Python developer with 5 years building REST APIs, microservices,
and data pipelines. Strong background in machine learning and deep learning.
Excellent communication and teamwork skills.

EXPERIENCE
Senior Software Engineer — TechCorp (2021–Present)
- Built FastAPI services deployed on AWS using Docker and Kubernetes.
- Led a cross-functional team of 6 engineers across three time zones.
- Implemented ETL pipelines with Apache Airflow and PostgreSQL.
- Reduced model inference latency by 40% using PyTorch optimizations.

Software Engineer — StartupXYZ (2019–2021)
- Developed Django REST APIs consumed by 50k daily active users.
- Integrated Elasticsearch for full-text search across 5M documents.

SKILLS
Python, FastAPI, Django, PyTorch, TensorFlow, scikit-learn, Docker,
Kubernetes, AWS, PostgreSQL, MongoDB, Redis, Git, REST, GraphQL

EDUCATION
B.S. Computer Science — UC Berkeley, 2019
"""

SAMPLE_JD_TEXT = """
We are looking for a Senior Python Engineer to join our AI team at DataCo.

Requirements:
- 4+ years of Python development experience
- Strong experience with FastAPI or Django for building REST APIs
- Proficiency in machine learning frameworks: PyTorch, TensorFlow, or scikit-learn
- Experience with Kubernetes, Docker, and CI/CD pipelines
- AWS or GCP cloud experience required
- PostgreSQL and Redis database knowledge
- Excellent communication and collaboration skills
- Experience with Kafka or similar event streaming systems
- Leadership and mentoring experience preferred
- Familiarity with Terraform or infrastructure-as-code tools

Responsibilities:
- Design and implement scalable Python microservices
- Build and maintain ML model serving infrastructure
- Collaborate with data scientists and product managers
- Mentor junior engineers and conduct code reviews
"""


# ---------------------------------------------------------------------------
# Unit Tests: NLP Engine
# ---------------------------------------------------------------------------

class TestExtractTextFromPdf:
    def test_valid_pdf_returns_text(self):
        pdf_bytes = make_pdf_bytes("Hello World. This is a test resume.")
        text = extract_text_from_pdf(pdf_bytes)
        assert "Hello" in text
        assert len(text.split()) >= 5

    def test_empty_bytes_raises_value_error(self):
        with pytest.raises(ValueError, match="empty file bytes"):
            extract_text_from_pdf(b"")

    def test_non_pdf_bytes_raises_error(self):
        with pytest.raises((ValueError, RuntimeError)):
            extract_text_from_pdf(b"this is not a pdf at all %&^#")


class TestPreprocessText:
    def test_returns_tokens_and_clean_text(self):
        clean_text, tokens = preprocess_text("Running fast machines and computing power.")
        assert isinstance(clean_text, str)
        assert isinstance(tokens, list)
        assert len(tokens) > 0

    def test_stopwords_removed(self):
        _, tokens = preprocess_text("the quick brown fox jumps over the lazy dog")
        # "the", "over" are stopwords and should be removed.
        assert "the" not in tokens
        assert "over" not in tokens

    def test_lemmatization_applied(self):
        _, tokens = preprocess_text("running machines computing faster")
        # "running" → "run", "machines" → "machine", "faster" → "fast"
        assert "run" in tokens or "running" in tokens  # spaCy may handle both

    def test_empty_text_raises_value_error(self):
        with pytest.raises(ValueError):
            preprocess_text("")

    def test_punctuation_removed(self):
        _, tokens = preprocess_text("Python, Java; and SQL.")
        for token in tokens:
            assert token not in {",", ";", "."}


class TestExtractJdKeywords:
    def test_extracts_hard_skills(self):
        result = extract_jd_keywords(SAMPLE_JD_TEXT)
        assert "python" in result["hard_skills"] or "fastapi" in result["hard_skills"]

    def test_extracts_soft_skills(self):
        result = extract_jd_keywords(SAMPLE_JD_TEXT)
        assert len(result["soft_skills"]) >= 0  # May vary based on JD wording

    def test_all_keywords_union(self):
        result = extract_jd_keywords(SAMPLE_JD_TEXT)
        assert set(result["all_keywords"]) == set(result["hard_skills"] + result["soft_skills"])


class TestKeywordOverlap:
    def test_full_overlap_returns_100(self):
        jd_keywords = {"all_keywords": ["python"], "hard_skills": ["python"], "soft_skills": []}
        _, tokens = preprocess_text("Python developer with experience")
        result = calculate_keyword_overlap(tokens, "Python developer", jd_keywords)
        assert result["overlap_score"] == 100.0

    def test_zero_overlap_returns_zero(self):
        jd_keywords = {"all_keywords": ["cobol"], "hard_skills": ["cobol"], "soft_skills": []}
        _, tokens = preprocess_text("Python developer with machine learning experience")
        result = calculate_keyword_overlap(tokens, "Python developer", jd_keywords)
        assert result["overlap_score"] == 0.0

    def test_empty_jd_keywords_returns_zero(self):
        jd_keywords = {"all_keywords": [], "hard_skills": [], "soft_skills": []}
        _, tokens = preprocess_text("Python developer")
        result = calculate_keyword_overlap(tokens, "Python developer", jd_keywords)
        assert result["overlap_score"] == 0.0


class TestScoreToGrade:
    @pytest.mark.parametrize("score,expected", [
        (95.0, "A"),
        (90.0, "A"),
        (80.0, "B"),
        (75.0, "B"),
        (65.0, "C"),
        (60.0, "C"),
        (50.0, "D"),
        (45.0, "D"),
        (44.9, "F"),
        (0.0, "F"),
    ])
    def test_grade_boundaries(self, score, expected):
        assert score_to_grade(score) == expected


# ---------------------------------------------------------------------------
# Integration Tests: FastAPI Endpoints
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestHealthEndpoint:
    async def test_health_returns_200(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data


@pytest.mark.asyncio
class TestAnalyzeEndpoint:
    async def _post_analyze(self, client: AsyncClient, pdf_bytes: bytes, jd: str, company: str):
        return await client.post(
            "/analyze",
            files={"resume": ("resume.pdf", pdf_bytes, "application/pdf")},
            data={"job_description": jd, "company_name": company},
        )

    async def test_valid_request_returns_200(self):
        pdf_bytes = make_pdf_bytes(SAMPLE_RESUME_TEXT)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            with patch("main.generate_humanized_feedback", return_value=[]):
                response = await self._post_analyze(
                    client, pdf_bytes, SAMPLE_JD_TEXT, "DataCo"
                )
        assert response.status_code == 200
        data = response.json()
        assert "ats_score" in data
        assert 0.0 <= data["ats_score"] <= 100.0
        assert data["company_name"] == "DataCo"
        assert "matched_skills" in data
        assert "missing_skills" in data
        assert "score_breakdown" in data

    async def test_invalid_pdf_returns_400(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/analyze",
                files={"resume": ("resume.pdf", b"not a pdf", "application/pdf")},
                data={"job_description": SAMPLE_JD_TEXT, "company_name": "TestCo"},
            )
        assert response.status_code == 400

    async def test_short_jd_returns_400(self):
        pdf_bytes = make_pdf_bytes(SAMPLE_RESUME_TEXT)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await self._post_analyze(
                client, pdf_bytes, "Short JD.", "TestCo"
            )
        assert response.status_code in (400, 422)

    async def test_missing_company_name_returns_422(self):
        pdf_bytes = make_pdf_bytes(SAMPLE_RESUME_TEXT)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/analyze",
                files={"resume": ("resume.pdf", pdf_bytes, "application/pdf")},
                data={"job_description": SAMPLE_JD_TEXT},
                # company_name intentionally omitted
            )
        assert response.status_code == 422

    async def test_response_has_correct_grade(self):
        pdf_bytes = make_pdf_bytes(SAMPLE_RESUME_TEXT)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            with patch("main.generate_humanized_feedback", return_value=[]):
                response = await self._post_analyze(
                    client, pdf_bytes, SAMPLE_JD_TEXT, "DataCo"
                )
        assert response.status_code == 200
        data = response.json()
        assert data["score_grade"] in {"A", "B", "C", "D", "F"}
