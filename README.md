# AeroATS — Intelligent ATS Optimization Engine

[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)](https://python.org)
[![spaCy](https://img.shields.io/badge/spaCy-3.7-09A3D5?logo=spacy)](https://spacy.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

AeroATS is a production-grade, serverless-ready backend that analyzes a candidate's resume against a Job Description using a hybrid NLP pipeline — combining exact keyword overlap analysis with deep semantic similarity scoring — and generates **humanized, actionable feedback** powered by Claude.

---

## Architecture Overview

```
POST /analyze
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│                    FastAPI (main.py)                     │
│                                                          │
│  ┌──────────┐  ┌────────────┐  ┌──────────────────────┐ │
│  │ PyMuPDF  │  │   spaCy    │  │  SentenceTransformer │ │
│  │ PDF →    │  │ Lemmatize  │  │  all-MiniLM-L6-v2    │ │
│  │ raw_text │  │ + filter   │  │  cosine similarity   │ │
│  └──────────┘  └────────────┘  └──────────────────────┘ │
│                                                          │
│  Keyword Overlap (40%)  +  Semantic Similarity (60%)    │
│                    ↓                                     │
│            Weighted ATS Score (0-100)                    │
│                    ↓                                     │
│  ┌──────────────────────────────────────────────────┐   │
│  │   Anthropic API (claude-opus-4-6)                │   │
│  │   Humanized feedback for each missing skill      │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone https://github.com/yourorg/aeroats.git
cd aeroats

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and set your ANTHROPIC_API_KEY
```

### 3. Run the server

```bash
uvicorn main:app --reload --port 8000
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

---

## Docker

### Build and run

```bash
docker build -t aeroats:latest .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-xxx aeroats:latest
```

### Docker Compose (recommended for local dev)

```bash
docker-compose up --build
```

---

## API Reference

### `POST /analyze`

Analyze a resume against a Job Description.

**Request (multipart/form-data):**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `resume` | File (PDF) | ✅ | Candidate's resume. Max 10MB, text-based PDF only. |
| `job_description` | string | ✅ | Full JD text. Minimum 30 words. |
| `company_name` | string | ✅ | Target company name for personalized feedback. |

**Response (200 OK):**

```json
{
  "company_name": "DataCo",
  "ats_score": 74.35,
  "score_grade": "B",
  "matched_skills": ["python", "fastapi", "docker", "kubernetes", "aws"],
  "missing_skills": [
    {
      "skill": "kafka",
      "category": "hard_skill",
      "importance": "important"
    },
    {
      "skill": "terraform",
      "category": "hard_skill",
      "importance": "nice_to_have"
    }
  ],
  "feedback": [
    {
      "title": "Highlight your Kafka event streaming experience",
      "suggestion": "The role explicitly requires event streaming knowledge...",
      "target_section": "Experience",
      "missing_skill": "kafka"
    }
  ],
  "score_breakdown": {
    "keyword_overlap_score": 62.5,
    "semantic_similarity_score": 81.2,
    "keyword_weight": 0.4,
    "semantic_weight": 0.6,
    "total_jd_keywords": 16,
    "matched_keyword_count": 10
  },
  "resume_word_count": 387,
  "jd_word_count": 214,
  "model_used": "all-MiniLM-L6-v2",
  "analysis_version": "1.0.0"
}
```

### `GET /health`

Returns service health status. Use for container liveness probes.

---

## Scoring Formula

```
ATS Score = (0.40 × keyword_overlap_score) + (0.60 × semantic_similarity_score)
```

| Grade | Score Range | Interpretation |
|-------|-------------|----------------|
| A | 90–100 | Excellent match — minimal changes needed |
| B | 75–89 | Good match — a few targeted additions recommended |
| C | 60–74 | Moderate match — significant gaps exist |
| D | 45–59 | Poor match — substantial rework advised |
| F | 0–44 | Very low match — reconsider role fit |

Weights are configurable via environment variables (`KEYWORD_WEIGHT`, `SEMANTIC_WEIGHT`).

---

## Project Structure

```
aeroats/
├── main.py              # FastAPI app, /analyze endpoint, startup events
├── models.py            # Pydantic v2 request/response models
├── utils/
│   ├── __init__.py      # Package exports
│   └── nlp_engine.py    # PDF extraction, preprocessing, scoring, feedback prompts
├── test_api.py          # pytest unit + integration tests
├── requirements.txt     # Python dependencies with versions
├── Dockerfile           # Multi-stage production Docker build
├── docker-compose.yml   # Local dev stack
├── .env.example         # Environment variable template
└── README.md            # This file
```

---

## Running Tests

```bash
pip install pytest pytest-asyncio pytest-cov httpx
pytest test_api.py -v --cov=. --cov-report=term-missing
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | **Required** for AI feedback. Get from console.anthropic.com |
| `ANTHROPIC_MODEL` | `claude-opus-4-6` | Anthropic model for feedback generation |
| `KEYWORD_WEIGHT` | `0.40` | Weight for keyword overlap in final score |
| `SEMANTIC_WEIGHT` | `0.60` | Weight for semantic similarity in final score |
| `MIN_JD_WORD_COUNT` | `30` | Minimum JD words for analysis |
| `MAX_PDF_SIZE_MB` | `10` | Maximum resume PDF size in MB |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
