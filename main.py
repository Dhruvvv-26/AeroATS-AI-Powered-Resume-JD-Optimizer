# =============================================================================
# AeroATS — main.py
# FastAPI application entry point.
#
# Server startup:
#   Development:  uvicorn main:app --reload --port 8000
#   Production:   uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
#   Docker:       CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
#
# API Documentation (auto-generated):
#   Swagger UI:  http://localhost:8000/docs
#   ReDoc:       http://localhost:8000/redoc
#   OpenAPI JSON: http://localhost:8000/openapi.json
#
# Architecture Notes:
#   - The /analyze endpoint is deliberately synchronous in its NLP calls.
#     spaCy and SentenceTransformer are CPU-bound; wrapping them in
#     asyncio.run_in_executor() would be the production upgrade path.
#   - The Anthropic API call for humanized feedback IS async to avoid
#     blocking the event loop during network I/O.
#   - All configuration is environment-variable driven for 12-factor compliance.
# =============================================================================

from __future__ import annotations

import json
import os
import time
from typing import List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from models import (
    AnalysisResponse,
    FeedbackItem,
    ScoreBreakdown,
    SkillGap,
)
from utils.nlp_engine import (
    build_feedback_prompt,
    calculate_keyword_overlap,
    calculate_similarity,
    classify_skill_importance,
    extract_jd_keywords,
    extract_text_from_pdf,
    preprocess_text,
    score_to_grade,
)

# ---------------------------------------------------------------------------
# 1. Environment & Configuration
# ---------------------------------------------------------------------------

load_dotenv()  # Load variables from .env file if present (dev convenience).

# Anthropic API — required for humanized feedback generation.
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-opus-4-6")

# Scoring weights — configurable via environment for easy A/B testing.
KEYWORD_WEIGHT: float = float(os.getenv("KEYWORD_WEIGHT", "0.40"))
SEMANTIC_WEIGHT: float = float(os.getenv("SEMANTIC_WEIGHT", "0.60"))

# Validation
if abs(KEYWORD_WEIGHT + SEMANTIC_WEIGHT - 1.0) > 1e-6:
    raise ValueError(
        f"KEYWORD_WEIGHT ({KEYWORD_WEIGHT}) + SEMANTIC_WEIGHT ({SEMANTIC_WEIGHT}) "
        f"must equal 1.0. Got {KEYWORD_WEIGHT + SEMANTIC_WEIGHT}."
    )

# File upload limits
MAX_PDF_SIZE_MB: int = int(os.getenv("MAX_PDF_SIZE_MB", "10"))
MAX_PDF_SIZE_BYTES: int = MAX_PDF_SIZE_MB * 1024 * 1024

# Minimum JD length to produce meaningful analysis
MIN_JD_WORD_COUNT: int = int(os.getenv("MIN_JD_WORD_COUNT", "30"))

logger.info(
    f"AeroATS starting. "
    f"Weights: keyword={KEYWORD_WEIGHT}, semantic={SEMANTIC_WEIGHT}. "
    f"Model: {ANTHROPIC_MODEL}."
)


# ---------------------------------------------------------------------------
# 2. FastAPI App Initialization
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AeroATS — Intelligent ATS Optimizer",
    description=(
        "Upload your resume PDF and a Job Description to receive a comprehensive "
        "ATS compatibility score, skill gap analysis, and AI-powered humanized "
        "feedback on how to tailor your resume for the role."
    ),
    version="1.0.0",
    contact={
        "name": "AeroATS Support",
        "email": "support@aeroats.ai",
    },
    license_info={
        "name": "MIT",
    },
    docs_url="/docs",
    redoc_url="/redoc",
)

# --- CORS Middleware ---
# Adjust allow_origins for production — use specific domains, not "*".
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# 3. Health Check Endpoint
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    tags=["System"],
    summary="Health check — verify service is running",
    response_description="Service status and version information.",
)
async def health_check() -> dict:
    """
    Lightweight endpoint for container orchestrators (Kubernetes liveness probe,
    Docker HEALTHCHECK, AWS ALB health check) to verify the service is up.
    """
    return {
        "status": "healthy",
        "service": "AeroATS",
        "version": "1.0.0",
        "model": ANTHROPIC_MODEL,
        "scoring_weights": {
            "keyword": KEYWORD_WEIGHT,
            "semantic": SEMANTIC_WEIGHT,
        },
    }


# ---------------------------------------------------------------------------
# 4. Anthropic API Helper — Humanized Feedback Generation
# ---------------------------------------------------------------------------

async def generate_humanized_feedback(
    company_name: str,
    missing_hard: List[str],
    missing_soft: List[str],
) -> List[FeedbackItem]:
    """
    Call the Anthropic Messages API to generate personalized, humanized feedback.

    This function:
      1. Builds a structured prompt listing all missing skills.
      2. Sends it to Claude (claude-opus-4-6 by default) via async HTTP.
      3. Parses the JSON response and validates each item into a FeedbackItem.
      4. Falls back gracefully if the API key is missing or the call fails.

    Args:
        company_name: Target company name for personalized advice.
        missing_hard: Missing hard skill names.
        missing_soft: Missing soft skill names.

    Returns:
        List of validated FeedbackItem objects. Empty list on failure.
    """
    if not ANTHROPIC_API_KEY:
        logger.warning(
            "ANTHROPIC_API_KEY not set. Skipping AI feedback generation. "
            "Set the key in your .env file or environment to enable this feature."
        )
        return _generate_fallback_feedback(missing_hard, missing_soft)

    if not missing_hard and not missing_soft:
        logger.info("No missing skills detected — skipping feedback generation.")
        return []

    prompt = build_feedback_prompt(company_name, missing_hard, missing_soft)

    payload = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": 2048,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
    }

    headers = {
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
    except httpx.TimeoutException:
        logger.error("Anthropic API call timed out after 45s. Returning fallback feedback.")
        return _generate_fallback_feedback(missing_hard, missing_soft)
    except httpx.HTTPStatusError as exc:
        logger.error(
            f"Anthropic API returned HTTP {exc.response.status_code}: "
            f"{exc.response.text[:300]}"
        )
        return _generate_fallback_feedback(missing_hard, missing_soft)
    except Exception as exc:
        logger.error(f"Unexpected error calling Anthropic API: {exc}")
        return _generate_fallback_feedback(missing_hard, missing_soft)

    # --- Parse Response ---
    try:
        api_data = response.json()
        # Extract the text block from the response content array.
        content_blocks = api_data.get("content", [])
        raw_text = ""
        for block in content_blocks:
            if block.get("type") == "text":
                raw_text = block.get("text", "")
                break

        if not raw_text.strip():
            raise ValueError("Empty text in Anthropic API response.")

        # Strip potential markdown code fences (```json ... ```).
        cleaned_json = raw_text.strip()
        if cleaned_json.startswith("```"):
            cleaned_json = cleaned_json.split("```")[1]
            if cleaned_json.startswith("json"):
                cleaned_json = cleaned_json[4:]
        cleaned_json = cleaned_json.strip().rstrip("```").strip()

        raw_feedback_list: list = json.loads(cleaned_json)

        feedback_items: List[FeedbackItem] = []
        for item in raw_feedback_list:
            # Validate and construct FeedbackItem — silently skip malformed items.
            try:
                fi = FeedbackItem(
                    title=str(item.get("title", "Improve your resume")),
                    suggestion=str(item.get("suggestion", "")),
                    target_section=str(item.get("target_section", "Experience")),
                    missing_skill=str(item.get("missing_skill", "")),
                )
                if fi.suggestion:  # Only include items with actual content.
                    feedback_items.append(fi)
            except Exception as parse_exc:
                logger.warning(f"Skipped malformed feedback item: {parse_exc}")
                continue

        logger.info(f"Generated {len(feedback_items)} feedback items from Anthropic API.")
        return feedback_items

    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.error(f"Failed to parse Anthropic API response as JSON: {exc}. Raw: {raw_text[:300]}")
        return _generate_fallback_feedback(missing_hard, missing_soft)


def _generate_fallback_feedback(
    missing_hard: List[str],
    missing_soft: List[str],
) -> List[FeedbackItem]:
    """
    Generate basic, template-based feedback when the Anthropic API is unavailable.
    This ensures the endpoint always returns actionable advice.

    Args:
        missing_hard: Missing hard skill names.
        missing_soft: Missing soft skill names.

    Returns:
        List of FeedbackItem with generic but still useful guidance.
    """
    feedback: List[FeedbackItem] = []

    for skill in missing_hard[:5]:  # Cap at 5 to avoid overwhelming the user.
        feedback.append(FeedbackItem(
            title=f"Add {skill.title()} to your resume",
            suggestion=(
                f"The job description explicitly mentions '{skill}' as a required skill. "
                f"If you have experience with {skill}, add a specific bullet point in your "
                f"most recent Experience entry describing how you used it and what outcome it produced. "
                f"If you're still learning it, consider adding it to a 'Currently Learning' "
                f"subsection of your Skills section along with a relevant side project."
            ),
            target_section="Experience",
            missing_skill=skill,
        ))

    for skill in missing_soft[:3]:  # Cap at 3 soft skills — quality over quantity.
        feedback.append(FeedbackItem(
            title=f"Demonstrate {skill.title()} through examples",
            suggestion=(
                f"'{skill.title()}' is listed in the job description but not evident in your resume. "
                f"Rather than adding it as a standalone keyword, weave it into your Experience bullets "
                f"using the STAR method (Situation, Task, Action, Result). "
                f"For example, describe a time you demonstrated {skill} and the measurable impact it had. "
                f"This approach satisfies ATS scanners AND impresses human reviewers."
            ),
            target_section="Experience",
            missing_skill=skill,
        ))

    return feedback


# ---------------------------------------------------------------------------
# 5. Core Analysis Endpoint — POST /analyze
# ---------------------------------------------------------------------------

@app.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Analysis"],
    summary="Analyze resume against a Job Description",
    response_description=(
        "Comprehensive ATS analysis including score, skill gaps, and humanized feedback."
    ),
)
async def analyze_resume(
    resume: UploadFile = File(
        ...,
        description=(
            "PDF file of the candidate's resume. "
            f"Maximum size: {MAX_PDF_SIZE_MB}MB. Must contain extractable text (not a scanned image)."
        ),
    ),
    job_description: str = Form(
        ...,
        description=(
            "Full text of the Job Description. "
            f"Must be at least {MIN_JD_WORD_COUNT} words for meaningful analysis."
        ),
        min_length=100,
    ),
    company_name: str = Form(
        ...,
        description="Name of the company the candidate is applying to (used in personalized feedback).",
        min_length=1,
        max_length=200,
    ),
) -> AnalysisResponse:
    """
    **Primary ATS Analysis Endpoint**

    Accepts a resume PDF and a Job Description, then runs a full multi-stage
    NLP pipeline to produce a comprehensive compatibility analysis.

    **Processing Pipeline:**
    1. **PDF Extraction** — PyMuPDF extracts clean text from all resume pages.
    2. **JD Validation** — Guards against empty or trivially short JDs.
    3. **Preprocessing** — spaCy lemmatizes and filters both texts.
    4. **Keyword Analysis** — Exact-match skill overlap with importance classification.
    5. **Semantic Scoring** — all-MiniLM-L6-v2 cosine similarity between embeddings.
    6. **Weighted Scoring** — 40% keyword overlap + 60% semantic similarity.
    7. **AI Feedback** — Claude generates personalized resume improvement advice.

    **Error Handling:**
    - 400: Invalid PDF, unreadable content, or JD too short.
    - 413: PDF file exceeds size limit.
    - 422: Form validation failure (missing fields, type mismatch).
    - 500: Unexpected internal error (logged server-side).
    """
    start_time = time.perf_counter()
    logger.info(
        f"New analysis request received. "
        f"Company: '{company_name}'. "
        f"File: '{resume.filename}'. "
        f"JD length: {len(job_description.split())} words."
    )

    # -------------------------------------------------------------------------
    # Stage 0: Input Validation
    # -------------------------------------------------------------------------

    # Validate file content type.
    if resume.content_type not in ("application/pdf", "application/octet-stream"):
        # Some clients send application/octet-stream for all binary files.
        # We check the extension as a fallback.
        if not (resume.filename or "").lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Invalid file type '{resume.content_type}'. "
                    "Please upload a PDF file (.pdf extension required)."
                ),
            )

    # Read the file content into memory.
    try:
        file_bytes: bytes = await resume.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read the uploaded file: {exc}",
        )

    # Enforce file size limit.
    if len(file_bytes) > MAX_PDF_SIZE_BYTES:
        file_mb = len(file_bytes) / (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Resume PDF is too large ({file_mb:.1f}MB). "
                f"Maximum allowed size is {MAX_PDF_SIZE_MB}MB."
            ),
        )

    # Validate JD word count.
    jd_word_count = len(job_description.split())
    if jd_word_count < MIN_JD_WORD_COUNT:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Job Description is too short ({jd_word_count} words). "
                f"Please provide at least {MIN_JD_WORD_COUNT} words for meaningful analysis. "
                "Tip: Paste the full JD including requirements, responsibilities, and qualifications."
            ),
        )

    # -------------------------------------------------------------------------
    # Stage 1: PDF Text Extraction
    # -------------------------------------------------------------------------
    logger.info("Stage 1: Extracting text from PDF...")
    try:
        resume_raw_text: str = extract_text_from_pdf(file_bytes)
    except ValueError as exc:
        # User-facing error (bad PDF, scanned image, encrypted, too short).
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except RuntimeError as exc:
        # Internal parsing error — log details but return a clean message.
        logger.error(f"PDF parsing error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "An error occurred while processing your PDF. "
                "Please ensure the file is a valid, non-corrupted PDF with text content."
            ),
        )

    resume_word_count = len(resume_raw_text.split())
    logger.info(f"PDF extraction complete. Resume word count: {resume_word_count}")

    # -------------------------------------------------------------------------
    # Stage 2: Text Preprocessing
    # -------------------------------------------------------------------------
    logger.info("Stage 2: Preprocessing texts with spaCy...")
    try:
        resume_clean_text, resume_tokens = preprocess_text(resume_raw_text)
        jd_clean_text, jd_tokens = preprocess_text(job_description)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Text preprocessing failed: {exc}",
        )
    except Exception as exc:
        logger.error(f"Unexpected preprocessing error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred during text processing. Please try again.",
        )

    logger.info(
        f"Preprocessing complete. "
        f"Resume tokens: {len(resume_tokens)}, JD tokens: {len(jd_tokens)}"
    )

    # -------------------------------------------------------------------------
    # Stage 3: JD Keyword Extraction
    # -------------------------------------------------------------------------
    logger.info("Stage 3: Extracting JD keywords...")
    try:
        jd_keywords = extract_jd_keywords(job_description)
    except Exception as exc:
        logger.error(f"Keyword extraction error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to extract keywords from the Job Description.",
        )

    total_jd_keywords = len(jd_keywords["all_keywords"])
    logger.info(
        f"JD keywords extracted: {total_jd_keywords} total "
        f"({len(jd_keywords['hard_skills'])} hard, {len(jd_keywords['soft_skills'])} soft)"
    )

    # Warn if JD keyword extraction yielded very few results — may indicate
    # a highly customized or domain-specific JD not covered by our taxonomy.
    if total_jd_keywords < 3:
        logger.warning(
            f"Only {total_jd_keywords} keywords extracted from JD. "
            "Consider expanding the taxonomy in utils/nlp_engine.py for this domain."
        )

    # -------------------------------------------------------------------------
    # Stage 4: Keyword Overlap Analysis
    # -------------------------------------------------------------------------
    logger.info("Stage 4: Calculating keyword overlap...")
    try:
        overlap_result = calculate_keyword_overlap(
            resume_tokens=resume_tokens,
            resume_raw=resume_raw_text,
            jd_keywords=jd_keywords,
        )
    except Exception as exc:
        logger.error(f"Keyword overlap calculation error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to calculate keyword overlap.",
        )

    keyword_overlap_score: float = overlap_result["overlap_score"]
    matched_skills: List[str] = overlap_result["matched"]
    missing_hard_raw: List[str] = overlap_result["missing_hard"]
    missing_soft_raw: List[str] = overlap_result["missing_soft"]

    logger.info(
        f"Keyword overlap: {overlap_result['matched_count']}/{total_jd_keywords} matched. "
        f"Score: {keyword_overlap_score:.1f}"
    )

    # -------------------------------------------------------------------------
    # Stage 5: Semantic Similarity Scoring
    # -------------------------------------------------------------------------
    logger.info("Stage 5: Computing semantic similarity...")
    try:
        # Note: We use the lightly-cleaned raw text (not fully preprocessed)
        # because sentence-transformers expect natural sentence structure.
        semantic_score: float = calculate_similarity(
            resume_text=resume_raw_text,
            jd_text=job_description,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(f"Semantic similarity error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute semantic similarity.",
        )

    logger.info(f"Semantic similarity score: {semantic_score:.2f}")

    # -------------------------------------------------------------------------
    # Stage 6: Weighted ATS Score Calculation
    # -------------------------------------------------------------------------
    logger.info("Stage 6: Computing weighted ATS score...")

    ats_score: float = round(
        (KEYWORD_WEIGHT * keyword_overlap_score) + (SEMANTIC_WEIGHT * semantic_score),
        2,
    )
    score_grade: str = score_to_grade(ats_score)

    logger.info(
        f"ATS Score: {ats_score:.2f} (grade: {score_grade}). "
        f"Keyword contrib: {KEYWORD_WEIGHT * keyword_overlap_score:.2f}. "
        f"Semantic contrib: {SEMANTIC_WEIGHT * semantic_score:.2f}."
    )

    # -------------------------------------------------------------------------
    # Stage 7: Skill Gap Classification (Enrich missing skills with metadata)
    # -------------------------------------------------------------------------
    logger.info("Stage 7: Classifying missing skill gaps...")

    missing_skill_gaps: List[SkillGap] = []

    for skill in missing_hard_raw:
        importance = classify_skill_importance(skill, job_description)
        missing_skill_gaps.append(SkillGap(
            skill=skill,
            category="hard_skill",
            importance=importance,
        ))

    for skill in missing_soft_raw:
        importance = classify_skill_importance(skill, job_description)
        missing_skill_gaps.append(SkillGap(
            skill=skill,
            category="soft_skill",
            importance=importance,
        ))

    # Sort: critical first, then important, then nice_to_have.
    importance_order = {"critical": 0, "important": 1, "nice_to_have": 2}
    missing_skill_gaps.sort(key=lambda sg: importance_order.get(sg.importance, 3))

    logger.info(
        f"Skill gaps classified: {len(missing_skill_gaps)} total "
        f"({sum(1 for sg in missing_skill_gaps if sg.importance == 'critical')} critical, "
        f"{sum(1 for sg in missing_skill_gaps if sg.importance == 'important')} important)"
    )

    # -------------------------------------------------------------------------
    # Stage 8: AI-Powered Humanized Feedback (Anthropic API)
    # -------------------------------------------------------------------------
    logger.info("Stage 8: Generating humanized feedback via Anthropic API...")

    # Only request feedback for the top N missing skills to keep prompts focused.
    feedback_hard = [sg.skill for sg in missing_skill_gaps if sg.category == "hard_skill"][:8]
    feedback_soft = [sg.skill for sg in missing_skill_gaps if sg.category == "soft_skill"][:4]

    feedback_items: List[FeedbackItem] = await generate_humanized_feedback(
        company_name=company_name,
        missing_hard=feedback_hard,
        missing_soft=feedback_soft,
    )

    logger.info(f"Feedback generation complete: {len(feedback_items)} items.")

    # -------------------------------------------------------------------------
    # Stage 9: Assemble and Return Response
    # -------------------------------------------------------------------------

    score_breakdown = ScoreBreakdown(
        keyword_overlap_score=keyword_overlap_score,
        semantic_similarity_score=semantic_score,
        keyword_weight=KEYWORD_WEIGHT,
        semantic_weight=SEMANTIC_WEIGHT,
        total_jd_keywords=total_jd_keywords,
        matched_keyword_count=overlap_result["matched_count"],
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
    logger.info(
        f"Analysis complete for '{company_name}'. "
        f"ATS Score: {ats_score:.2f} ({score_grade}). "
        f"Total time: {elapsed_ms}ms."
    )

    return AnalysisResponse(
        company_name=company_name,
        ats_score=ats_score,
        score_grade=score_grade,
        matched_skills=matched_skills,
        missing_skills=missing_skill_gaps,
        feedback=feedback_items,
        score_breakdown=score_breakdown,
        resume_word_count=resume_word_count,
        jd_word_count=jd_word_count,
        model_used="all-MiniLM-L6-v2",
        analysis_version="1.0.0",
    )


# ---------------------------------------------------------------------------
# 6. Global Exception Handler — Catch-all for unhandled errors
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception) -> JSONResponse:
    """
    Catch-all exception handler to prevent raw Python tracebacks from leaking
    to API consumers. Logs full details server-side while returning a clean
    error message to the client.
    """
    logger.exception(f"Unhandled exception on {request.method} {request.url}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": (
                "An unexpected internal error occurred. "
                "Our team has been notified. Please try again in a moment."
            ),
            "error_type": type(exc).__name__,
        },
    )


# ---------------------------------------------------------------------------
# 7. Application Startup / Shutdown Events
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def on_startup():
    """
    Executed once when the ASGI server starts.
    Use this hook to:
      - Warm up the embedding model by running a dummy inference.
      - Verify required environment variables.
      - Initialize database connections (if added in future versions).
    """
    logger.info("AeroATS API starting up...")

    # Warm up the sentence transformer to avoid cold-start latency on the first request.
    from utils.nlp_engine import _SENTENCE_MODEL
    _ = _SENTENCE_MODEL.encode(["warmup"], show_progress_bar=False)
    logger.info("SentenceTransformer model warmed up. Ready to serve requests.")

    if not ANTHROPIC_API_KEY:
        logger.warning(
            "⚠️  ANTHROPIC_API_KEY is not set. "
            "Humanized feedback will use template-based fallbacks. "
            "Set the key in your .env file to enable AI-powered feedback."
        )
    else:
        logger.info(f"Anthropic API configured. Model: {ANTHROPIC_MODEL}.")


@app.on_event("shutdown")
async def on_shutdown():
    """Graceful shutdown hook — clean up resources if needed."""
    logger.info("AeroATS API shutting down. Goodbye.")
