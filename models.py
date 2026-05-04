# =============================================================================
# AeroATS — models.py
# Pydantic v2 data models for API request validation and response serialization.
#
# Design Philosophy:
#   - Every field is documented with Field() descriptions so the auto-generated
#     OpenAPI/Swagger docs at /docs are self-explanatory for any consumer.
#   - Response models use strict types to prevent silent serialization bugs.
#   - The nested SkillGap and FeedbackItem models enforce structured JSON output
#     that frontend clients can rely on without additional parsing logic.
# =============================================================================

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Sub-models used inside the main response
# ---------------------------------------------------------------------------

class SkillGap(BaseModel):
    """
    Represents a single skill that was identified in the Job Description
    but is absent (or not sufficiently present) in the resume.
    """
    skill: str = Field(
        ...,
        description="The raw keyword or skill phrase as extracted from the JD.",
        examples=["Kubernetes", "stakeholder management"],
    )
    category: str = Field(
        ...,
        description="Broad classification: 'hard_skill', 'soft_skill', or 'tool'.",
        examples=["hard_skill", "soft_skill", "tool"],
    )
    importance: str = Field(
        ...,
        description=(
            "Relative importance inferred from JD frequency/position: "
            "'critical', 'important', or 'nice_to_have'."
        ),
        examples=["critical", "important", "nice_to_have"],
    )


class FeedbackItem(BaseModel):
    """
    A single, actionable, humanized piece of advice telling the candidate
    *how* to incorporate a missing skill into their resume narrative.
    """
    title: str = Field(
        ...,
        description="Short imperative title for the suggestion (≤ 8 words).",
        examples=["Showcase your Kubernetes deployment experience"],
    )
    suggestion: str = Field(
        ...,
        description=(
            "2-4 sentence humanized guidance. Explains WHY the skill matters "
            "for this role and HOW to weave it into bullet points, a summary, "
            "or a projects section without keyword-stuffing."
        ),
    )
    target_section: str = Field(
        ...,
        description=(
            "The resume section most appropriate for this addition: "
            "'Summary', 'Experience', 'Skills', 'Projects', or 'Certifications'."
        ),
        examples=["Experience", "Skills"],
    )
    missing_skill: str = Field(
        ...,
        description="The specific skill this feedback item addresses.",
        examples=["Kubernetes"],
    )


class ScoreBreakdown(BaseModel):
    """
    Transparent scoring breakdown so users understand what drove their ATS score.
    """
    keyword_overlap_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description=(
            "Raw keyword overlap score (0-100). Computed as: "
            "(matched_keyword_count / total_jd_keyword_count) × 100."
        ),
    )
    semantic_similarity_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description=(
            "Cosine similarity between resume and JD sentence embeddings, "
            "scaled to 0-100."
        ),
    )
    keyword_weight: float = Field(
        default=0.40,
        description="Weight applied to keyword_overlap_score in the final ATS score.",
    )
    semantic_weight: float = Field(
        default=0.60,
        description="Weight applied to semantic_similarity_score in the final ATS score.",
    )
    total_jd_keywords: int = Field(
        ...,
        description="Total number of unique keywords/skills extracted from the JD.",
    )
    matched_keyword_count: int = Field(
        ...,
        description="Number of JD keywords found in the resume.",
    )


# ---------------------------------------------------------------------------
# Top-level Response Model
# ---------------------------------------------------------------------------

class AnalysisResponse(BaseModel):
    """
    The complete ATS analysis result returned by POST /analyze.

    ATS Score Interpretation:
      90-100 → Excellent match — minimal changes needed.
      70-89  → Good match — a few targeted additions recommended.
      50-69  → Moderate match — significant gaps exist; rework advised.
      0-49   → Low match — consider whether this role aligns with your profile.
    """

    # --- Identity ---
    company_name: str = Field(
        ...,
        description="The company name provided in the request, echoed for UI convenience.",
    )

    # --- Core Score ---
    ats_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description=(
            "Weighted final ATS score out of 100. "
            "Formula: (keyword_weight × keyword_overlap_score) + "
            "(semantic_weight × semantic_similarity_score)."
        ),
        examples=[74.3],
    )

    score_grade: str = Field(
        ...,
        description="Letter grade: 'A', 'B', 'C', 'D', or 'F' derived from ats_score.",
        examples=["B"],
    )

    # --- Skill Analysis ---
    matched_skills: List[str] = Field(
        default_factory=list,
        description="Skills/keywords from the JD that were found in the resume.",
        examples=[["Python", "REST API", "communication"]],
    )

    missing_skills: List[SkillGap] = Field(
        default_factory=list,
        description=(
            "Skills/keywords present in the JD but absent from the resume, "
            "enriched with category and importance metadata."
        ),
    )

    # --- Humanized Feedback ---
    feedback: List[FeedbackItem] = Field(
        default_factory=list,
        description=(
            "Prioritized, actionable suggestions for improving the resume. "
            "Ordered from most to least impactful based on skill importance."
        ),
    )

    # --- Transparency ---
    score_breakdown: ScoreBreakdown = Field(
        ...,
        description="Granular scoring breakdown for full transparency.",
    )

    # --- Meta ---
    resume_word_count: int = Field(
        ...,
        description="Approximate word count of the extracted resume text.",
    )
    jd_word_count: int = Field(
        ...,
        description="Word count of the provided Job Description.",
    )
    model_used: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-Transformer model used for semantic scoring.",
    )
    analysis_version: str = Field(
        default="1.0.0",
        description="AeroATS analysis engine version for reproducibility.",
    )

    @field_validator("ats_score", "score_breakdown", mode="before")
    @classmethod
    def round_score(cls, v):
        """Round float scores to 2 decimal places for clean output."""
        if isinstance(v, float):
            return round(v, 2)
        return v


# ---------------------------------------------------------------------------
# Internal helper: not exposed via API but used within the engine pipeline
# ---------------------------------------------------------------------------

class ParsedResume(BaseModel):
    """
    Internal representation of a parsed and preprocessed resume.
    Used as an intermediate data transfer object between pipeline stages.
    """
    raw_text: str = Field(..., description="Raw extracted text from PDF.")
    clean_text: str = Field(..., description="Lemmatized, stopword-free text.")
    tokens: List[str] = Field(
        default_factory=list,
        description="Individual lemmatized tokens after preprocessing.",
    )
    word_count: int = Field(..., description="Word count of raw_text.")


class ParsedJD(BaseModel):
    """
    Internal representation of a parsed and preprocessed Job Description.
    """
    raw_text: str = Field(..., description="Raw JD text as provided by the user.")
    clean_text: str = Field(..., description="Lemmatized, stopword-free JD text.")
    keywords: List[str] = Field(
        default_factory=list,
        description="Deduplicated keyword list extracted from the JD.",
    )
    hard_skills: List[str] = Field(
        default_factory=list,
        description="Technical skills, tools, frameworks, and certifications.",
    )
    soft_skills: List[str] = Field(
        default_factory=list,
        description="Interpersonal and transferable skills.",
    )
    word_count: int = Field(..., description="Word count of raw_text.")
