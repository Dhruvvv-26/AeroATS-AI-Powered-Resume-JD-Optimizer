# =============================================================================
# AeroATS — utils/nlp_engine.py
# Core NLP pipeline: PDF extraction, text preprocessing, and semantic scoring.
#
# Architecture Notes:
#   - Models are loaded ONCE at module import time (singleton pattern).
#     This avoids re-loading 80MB+ model weights on every API request,
#     which would make the service unusably slow under load.
#   - All public functions return plain Python primitives or simple dicts
#     so they remain independently testable without FastAPI or Pydantic.
#   - spaCy and SentenceTransformer are treated as "heavy" dependencies;
#     their load() calls are wrapped in try/except with clear error messages
#     to surface misconfigured environments early (e.g., missing model download).
# =============================================================================

from __future__ import annotations

import io
import re
from typing import Dict, List, Set, Tuple

import fitz  # PyMuPDF
import numpy as np
import spacy
from loguru import logger
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. Singleton Model Loading
#    Load once at import time; fail loudly if the environment isn't set up.
# ---------------------------------------------------------------------------

# --- spaCy ---
try:
    _NLP = spacy.load("en_core_web_sm")
    logger.info("spaCy model 'en_core_web_sm' loaded successfully.")
except OSError as exc:
    raise RuntimeError(
        "spaCy model 'en_core_web_sm' not found. "
        "Run: python -m spacy download en_core_web_sm"
    ) from exc

# --- Sentence-Transformers ---
_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
try:
    _SENTENCE_MODEL = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    logger.info(f"SentenceTransformer model '{_EMBEDDING_MODEL_NAME}' loaded successfully.")
except Exception as exc:
    raise RuntimeError(
        f"Failed to load SentenceTransformer model '{_EMBEDDING_MODEL_NAME}'. "
        "Ensure 'sentence-transformers' is installed and the model is accessible."
    ) from exc


# ---------------------------------------------------------------------------
# 2. Curated Skill Taxonomies
#    These lists are used to classify extracted keywords as hard vs. soft skills
#    and to flag critical missing competencies.
# ---------------------------------------------------------------------------

# Common hard skills: technologies, tools, frameworks, methodologies
HARD_SKILL_KEYWORDS: Set[str] = {
    # Programming Languages
    "python", "java", "javascript", "typescript", "go", "golang", "rust",
    "c++", "c#", "scala", "kotlin", "swift", "r", "matlab", "bash", "sql",
    # Frameworks & Libraries
    "fastapi", "django", "flask", "react", "angular", "vue", "node", "nodejs",
    "spring", "express", "next", "tensorflow", "pytorch", "keras", "sklearn",
    "scikit-learn", "pandas", "numpy", "spark", "hadoop", "kafka",
    # Cloud & DevOps
    "aws", "gcp", "azure", "docker", "kubernetes", "k8s", "terraform",
    "ansible", "jenkins", "cicd", "ci/cd", "github actions", "gitlab ci",
    "airflow", "mlflow", "kubeflow",
    # Databases
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "cassandra",
    "dynamodb", "bigquery", "snowflake", "databricks",
    # Data & ML Concepts
    "machine learning", "deep learning", "nlp", "computer vision", "llm",
    "rag", "fine-tuning", "bert", "gpt", "transformers", "embeddings",
    "data engineering", "etl", "data pipeline", "feature engineering",
    "model deployment", "model serving", "a/b testing", "statistics",
    # Methodologies
    "agile", "scrum", "kanban", "tdd", "bdd", "rest", "restful", "graphql",
    "microservices", "monorepo", "event-driven", "ddd",
    # Security
    "oauth", "jwt", "ssl", "tls", "penetration testing", "soc2",
    # Other Technical
    "api", "sdk", "cli", "git", "linux", "unix", "regex", "json", "xml",
    "protobuf", "grpc", "websocket",
}

# Soft skills: interpersonal, leadership, communication competencies
SOFT_SKILL_KEYWORDS: Set[str] = {
    "communication", "collaboration", "teamwork", "leadership", "mentoring",
    "problem solving", "problem-solving", "critical thinking", "adaptability",
    "time management", "project management", "stakeholder management",
    "cross-functional", "presentation", "negotiation", "conflict resolution",
    "decision making", "analytical", "attention to detail", "creativity",
    "initiative", "ownership", "accountability", "empathy", "customer focus",
    "verbal communication", "written communication", "organizational skills",
    "prioritization", "multitasking", "resilience", "work ethic",
}


# ---------------------------------------------------------------------------
# 3. PDF Text Extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract and minimally clean raw text from a PDF resume.

    Strategy:
      1. Open the in-memory bytes with PyMuPDF (no temp files needed).
      2. Iterate over each page, extracting text in "text" mode (preserves
         reading order better than "blocks" for most resume layouts).
      3. Join pages with double newlines to preserve section structure.
      4. Apply lightweight regex cleaning to remove artifacts without
         destroying meaningful content (e.g., email addresses stay intact).

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.

    Returns:
        Cleaned plaintext string of the resume contents.

    Raises:
        ValueError: If the PDF is unreadable, encrypted, or yields no text.
        RuntimeError: If PyMuPDF itself encounters a fatal parsing error.
    """
    if not file_bytes:
        raise ValueError("Received empty file bytes. The uploaded PDF appears to be blank.")

    try:
        # Open PDF from bytes using an in-memory stream — no disk I/O required.
        pdf_stream = io.BytesIO(file_bytes)
        pdf_document = fitz.open(stream=pdf_stream, filetype="pdf")
    except fitz.EmptyFileError:
        raise ValueError("The PDF file is empty or corrupted and cannot be opened.")
    except Exception as exc:
        raise RuntimeError(f"PyMuPDF failed to open the PDF: {exc}") from exc

    # Guard: Encrypted PDFs require a password; we cannot process them.
    if pdf_document.is_encrypted:
        pdf_document.close()
        raise ValueError(
            "The uploaded PDF is password-protected. "
            "Please provide an unlocked version of your resume."
        )

    page_texts: List[str] = []

    for page_num in range(len(pdf_document)):
        page = pdf_document.load_page(page_num)
        # "text" flag preserves natural reading order across columns.
        page_text = page.get_text("text")
        if page_text.strip():
            page_texts.append(page_text)

    pdf_document.close()

    if not page_texts:
        raise ValueError(
            "No extractable text was found in the PDF. "
            "This may be a scanned image-only PDF. Please use a text-based PDF."
        )

    # Combine all pages into a single document string.
    raw_text = "\n\n".join(page_texts)

    # --- Minimal Cleaning ---
    # Remove null bytes and non-printable control characters (except \n, \t).
    raw_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text)

    # Collapse 3+ consecutive newlines into exactly two (preserve section breaks).
    raw_text = re.sub(r"\n{3,}", "\n\n", raw_text)

    # Collapse multiple spaces/tabs into a single space per line.
    raw_text = re.sub(r"[ \t]{2,}", " ", raw_text)

    # Strip leading/trailing whitespace from the entire document.
    raw_text = raw_text.strip()

    if len(raw_text.split()) < 50:
        raise ValueError(
            f"The extracted resume text is too short ({len(raw_text.split())} words). "
            "A minimum of 50 words is required for meaningful analysis. "
            "Please ensure your PDF contains readable text content."
        )

    logger.debug(f"PDF extraction complete. Extracted {len(raw_text.split())} words.")
    return raw_text


# ---------------------------------------------------------------------------
# 4. Text Preprocessing (spaCy Pipeline)
# ---------------------------------------------------------------------------

def preprocess_text(text: str) -> Tuple[str, List[str]]:
    """
    Normalize and lemmatize text using spaCy's 'en_core_web_sm' pipeline.

    Processing Steps:
      1. Lowercase the entire text (case-insensitive matching).
      2. Run through spaCy's tokenizer, tagger, and lemmatizer.
      3. Filter out: stopwords, punctuation, whitespace, single characters,
         and purely numeric tokens (page numbers, dates formatted as digits).
      4. Return both the joined clean string AND the raw token list for
         downstream operations (keyword extraction, set operations).

    Args:
        text: Raw text string (resume or JD).

    Returns:
        Tuple of:
          - clean_text (str): Space-joined lemmatized tokens.
          - tokens (List[str]): Individual lemmatized token strings.

    Raises:
        ValueError: If the input text is empty after cleaning.
    """
    if not text or not text.strip():
        raise ValueError("Cannot preprocess an empty text string.")

    # spaCy processes the entire document in one pass for efficiency.
    # Disable 'parser' and 'ner' since we only need lemmatization here —
    # this reduces per-call latency by ~40% for long documents.
    doc = _NLP(text.lower(), disable=["parser", "ner"])

    tokens: List[str] = []
    for token in doc:
        # Skip stopwords (spaCy's built-in list covers ~326 English stopwords).
        if token.is_stop:
            continue
        # Skip punctuation (commas, periods, bullets, dashes, etc.).
        if token.is_punct:
            continue
        # Skip pure whitespace tokens.
        if token.is_space:
            continue
        # Skip single-character tokens (unlikely to be meaningful keywords).
        if len(token.lemma_) <= 1:
            continue
        # Skip purely numeric tokens (e.g., "2024", "3", "100").
        if token.like_num or token.is_digit:
            continue
        # Use the lemma (base form) for normalization: "running" → "run".
        tokens.append(token.lemma_)

    if not tokens:
        raise ValueError("Text preprocessing produced zero tokens. Input may be uninformative.")

    clean_text = " ".join(tokens)
    logger.debug(f"Preprocessing complete. {len(tokens)} tokens retained.")
    return clean_text, tokens


# ---------------------------------------------------------------------------
# 5. Keyword Extraction from JD
# ---------------------------------------------------------------------------

def extract_jd_keywords(jd_text: str) -> Dict[str, List[str]]:
    """
    Extract and classify keywords from a Job Description into hard and soft skills.

    Method:
      - Preprocess the JD text to get lemmatized tokens.
      - Use bigram (2-word phrase) detection for multi-word skills like
        "machine learning", "project management", etc.
      - Classify each keyword against the curated HARD_SKILL_KEYWORDS and
        SOFT_SKILL_KEYWORDS taxonomies.
      - Fall back to "hard_skill" for unclassified technical-looking tokens
        (heuristic: capitalized in original, or contains digits/special chars).

    Args:
        jd_text: Raw Job Description text.

    Returns:
        Dict with keys:
          - 'all_keywords': Combined deduplicated list.
          - 'hard_skills': Technical skills, tools, methodologies.
          - 'soft_skills': Interpersonal and transferable skills.
    """
    _, tokens = preprocess_text(jd_text)
    jd_lower = jd_text.lower()

    found_hard: List[str] = []
    found_soft: List[str] = []

    # --- Multi-word phrase matching first (greedy) ---
    # Check for known 2-word skill phrases in the original JD text.
    all_skills = HARD_SKILL_KEYWORDS | SOFT_SKILL_KEYWORDS
    multi_word_skills = {s for s in all_skills if " " in s}
    matched_multi: Set[str] = set()

    for phrase in multi_word_skills:
        if phrase in jd_lower:
            matched_multi.add(phrase)
            if phrase in HARD_SKILL_KEYWORDS:
                found_hard.append(phrase)
            else:
                found_soft.append(phrase)

    # --- Single-word token matching ---
    token_set = set(tokens)
    for token in token_set:
        if token in HARD_SKILL_KEYWORDS:
            found_hard.append(token)
        elif token in SOFT_SKILL_KEYWORDS:
            found_soft.append(token)

    # Deduplicate while preserving discovery order.
    seen: Set[str] = set()
    deduped_hard, deduped_soft = [], []
    for skill in found_hard:
        if skill not in seen:
            seen.add(skill)
            deduped_hard.append(skill)
    for skill in found_soft:
        if skill not in seen:
            seen.add(skill)
            deduped_soft.append(skill)

    all_keywords = deduped_hard + deduped_soft

    logger.debug(
        f"JD keyword extraction: {len(deduped_hard)} hard skills, "
        f"{len(deduped_soft)} soft skills."
    )
    return {
        "all_keywords": all_keywords,
        "hard_skills": deduped_hard,
        "soft_skills": deduped_soft,
    }


# ---------------------------------------------------------------------------
# 6. Keyword Overlap Analysis
# ---------------------------------------------------------------------------

def calculate_keyword_overlap(
    resume_tokens: List[str],
    resume_raw: str,
    jd_keywords: Dict[str, List[str]],
) -> Dict:
    """
    Compute exact-match keyword overlap between resume and JD keywords.

    Matching Logic:
      - For single-word skills: check if the lemmatized token appears in the
        resume's token set (O(1) set lookup).
      - For multi-word skills: check if the original phrase appears in the
        lowercased raw resume text (substring match preserves phrases like
        "machine learning" that lemmatization would split).

    Args:
        resume_tokens: Lemmatized tokens from the resume.
        resume_raw: Original raw resume text (for multi-word phrase matching).
        jd_keywords: Output dict from extract_jd_keywords().

    Returns:
        Dict with:
          - 'matched': List of matched skill strings.
          - 'missing_hard': Missing hard skills.
          - 'missing_soft': Missing soft skills.
          - 'overlap_score': Float 0-100.
    """
    resume_token_set = set(resume_tokens)
    resume_raw_lower = resume_raw.lower()

    matched: List[str] = []
    missing_hard: List[str] = []
    missing_soft: List[str] = []

    def _skill_present(skill: str) -> bool:
        """Return True if the skill appears in the resume by any match strategy."""
        if " " in skill:
            # Multi-word: substring match on raw text.
            return skill in resume_raw_lower
        else:
            # Single-word: set membership on lemmatized tokens.
            return skill in resume_token_set

    for skill in jd_keywords["hard_skills"]:
        if _skill_present(skill):
            matched.append(skill)
        else:
            missing_hard.append(skill)

    for skill in jd_keywords["soft_skills"]:
        if _skill_present(skill):
            matched.append(skill)
        else:
            missing_soft.append(skill)

    total_jd_skills = len(jd_keywords["all_keywords"])
    if total_jd_skills == 0:
        overlap_score = 0.0
    else:
        overlap_score = (len(matched) / total_jd_skills) * 100.0

    logger.debug(
        f"Keyword overlap: {len(matched)}/{total_jd_skills} matched. "
        f"Score: {overlap_score:.1f}"
    )
    return {
        "matched": matched,
        "missing_hard": missing_hard,
        "missing_soft": missing_soft,
        "overlap_score": round(overlap_score, 2),
        "total_jd_skills": total_jd_skills,
        "matched_count": len(matched),
    }


# ---------------------------------------------------------------------------
# 7. Semantic Similarity Scoring
# ---------------------------------------------------------------------------

def calculate_similarity(resume_text: str, jd_text: str) -> float:
    """
    Compute the semantic cosine similarity between a resume and a JD.

    Why semantic similarity over keyword matching alone?
      A candidate may describe "container orchestration" without using the word
      "Kubernetes", or discuss "cross-team collaboration" instead of "teamwork".
      Embedding-based similarity captures these conceptual parallels that
      exact-match fails to detect.

    Implementation:
      1. Encode both texts into 384-dimensional dense vectors using
         'all-MiniLM-L6-v2', a lightweight but accurate bi-encoder model.
      2. Compute cosine similarity between the two vectors.
      3. Scale from [-1, 1] cosine range to [0, 100] percentage range.
         (In practice, natural language similarities cluster in [0.2, 0.95].)

    Args:
        resume_text: Cleaned (but not aggressively preprocessed) resume text.
                     We use the lightly-cleaned raw text here rather than the
                     fully lemmatized version because the embedding model was
                     trained on natural sentence structure.
        jd_text: Job Description text.

    Returns:
        Semantic similarity score scaled to [0.0, 100.0].

    Raises:
        ValueError: If either text is empty.
    """
    if not resume_text.strip():
        raise ValueError("Resume text is empty; cannot compute semantic similarity.")
    if not jd_text.strip():
        raise ValueError("JD text is empty; cannot compute semantic similarity.")

    # Encode both documents. show_progress_bar=False keeps logs clean in production.
    logger.debug("Generating sentence embeddings...")
    embeddings = _SENTENCE_MODEL.encode(
        [resume_text, jd_text],
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,  # L2-normalize → cosine_similarity = dot product
    )

    resume_embedding = embeddings[0].reshape(1, -1)  # shape: (1, 384)
    jd_embedding = embeddings[1].reshape(1, -1)      # shape: (1, 384)

    # cosine_similarity returns a 2D array; extract the scalar.
    raw_cosine: float = float(cosine_similarity(resume_embedding, jd_embedding)[0][0])

    # Clamp to [0, 1] (normalized embeddings guarantee non-negative cosine,
    # but floating-point arithmetic can produce values like -0.0001).
    raw_cosine = max(0.0, min(1.0, raw_cosine))

    # Scale to [0, 100] percentage.
    similarity_score = raw_cosine * 100.0

    logger.debug(f"Semantic similarity: raw_cosine={raw_cosine:.4f}, score={similarity_score:.2f}")
    return round(similarity_score, 2)


# ---------------------------------------------------------------------------
# 8. Importance Classification Heuristic
# ---------------------------------------------------------------------------

def classify_skill_importance(
    skill: str,
    jd_text: str,
    position_threshold: float = 0.35,
) -> str:
    """
    Estimate the importance of a skill based on its frequency and position in the JD.

    Heuristic:
      - 'critical': Appears in the first 35% of the JD (requirements usually
        come before nice-to-haves) AND appears 2+ times.
      - 'important': Appears at least once anywhere.
      - 'nice_to_have': Default if no match is found (shouldn't occur since
        we only classify skills already confirmed to be in the JD).

    Args:
        skill: The skill string to evaluate.
        jd_text: Raw JD text.
        position_threshold: Fraction of JD length considered "early" (0-1).

    Returns:
        Importance string: 'critical', 'important', or 'nice_to_have'.
    """
    jd_lower = jd_text.lower()
    occurrences = jd_lower.count(skill.lower())

    if occurrences == 0:
        return "nice_to_have"

    # Find the first occurrence as a fraction of total document length.
    first_idx = jd_lower.find(skill.lower())
    relative_position = first_idx / max(len(jd_lower), 1)

    if relative_position <= position_threshold and occurrences >= 2:
        return "critical"
    elif occurrences >= 1:
        return "important"
    else:
        return "nice_to_have"


# ---------------------------------------------------------------------------
# 9. Humanized Feedback Generation
# ---------------------------------------------------------------------------

# Prompt template — populated at runtime with specific missing skills.
# This is sent to the Anthropic API via the FastAPI layer, but the template
# is defined here in the NLP engine to keep prompt logic co-located with
# the analysis logic.

FEEDBACK_PROMPT_TEMPLATE = """You are an expert resume coach and career strategist specializing in ATS optimization.

A candidate is applying to {company_name}. Their resume is MISSING the following skills that appear in the job description:

Missing Hard Skills: {missing_hard}
Missing Soft Skills: {missing_soft}

For each missing skill (or related group of skills), generate ONE actionable, humanized feedback item.

Rules:
- Be specific and encouraging, not generic.
- Explain HOW to incorporate the skill — don't just say "add this keyword."
- Suggest WHERE in the resume to add it (Summary, Experience, Skills, Projects, Certifications).
- Reference real-world resume strategies (e.g., "In your most recent role, quantify the impact of your {skill} work with metrics").
- Write in second person ("you", "your").
- Limit each suggestion to 3-4 sentences maximum.

Respond ONLY with a valid JSON array. Each element must have EXACTLY these keys:
- "title": string (≤ 8 words, imperative)
- "suggestion": string (3-4 sentences of actionable advice)
- "target_section": one of ["Summary", "Experience", "Skills", "Projects", "Certifications"]
- "missing_skill": string (the specific skill this item addresses)

Example format:
[
  {{
    "title": "Demonstrate your Kubernetes orchestration skills",
    "suggestion": "Your experience managing containerized workloads is relevant here. In your Experience section, add a bullet point describing a deployment pipeline or service you managed using Kubernetes — ideally with a metric like uptime percentage or deployment frequency. If you haven't used Kubernetes directly, mention adjacent tools like Docker Compose or ECS and express familiarity with container orchestration principles.",
    "target_section": "Experience",
    "missing_skill": "kubernetes"
  }}
]

Generate feedback for ALL missing skills. If there are no missing skills, return an empty array [].
"""


def build_feedback_prompt(
    company_name: str,
    missing_hard: List[str],
    missing_soft: List[str],
) -> str:
    """
    Populate the feedback prompt template with actual missing skill data.

    Args:
        company_name: Target company name for personalized advice.
        missing_hard: List of missing hard skill strings.
        missing_soft: List of missing soft skill strings.

    Returns:
        Formatted prompt string ready to send to the LLM API.
    """
    hard_str = ", ".join(missing_hard) if missing_hard else "None"
    soft_str = ", ".join(missing_soft) if missing_soft else "None"

    return FEEDBACK_PROMPT_TEMPLATE.format(
        company_name=company_name,
        missing_hard=hard_str,
        missing_soft=soft_str,
    )


# ---------------------------------------------------------------------------
# 10. Score → Grade Converter
# ---------------------------------------------------------------------------

def score_to_grade(score: float) -> str:
    """
    Convert a numeric ATS score (0-100) to a letter grade.

    Thresholds:
      90-100 → A (Excellent)
      75-89  → B (Good)
      60-74  → C (Fair)
      45-59  → D (Poor)
      0-44   → F (Needs significant work)

    Args:
        score: Float ATS score in [0, 100].

    Returns:
        Letter grade string.
    """
    if score >= 90:
        return "A"
    elif score >= 75:
        return "B"
    elif score >= 60:
        return "C"
    elif score >= 45:
        return "D"
    else:
        return "F"
