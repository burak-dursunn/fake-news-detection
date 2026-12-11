"""Evidence-grounded claim verification, kept separate from news classification."""

from .schemas import VerificationRequest, VerificationResponse, Verdict

__all__ = ["VerificationRequest", "VerificationResponse", "Verdict"]
