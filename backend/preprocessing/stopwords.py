"""
Lightweight multilingual stopword support.

scikit-learn's TfidfVectorizer only ships a built-in stopword list for
English. For Arabic and Urdu text we supply small curated stopword lists
(common function words: prepositions, conjunctions, pronouns) so that
TF-IDF-based semantic chunking and near-duplicate detection aren't diluted
by high-frequency function words the way they would be if English
stopwords were applied to non-English text (a no-op) or no stopword list
were applied at all.

These lists are intentionally compact - covering the highest-frequency
function words - rather than exhaustive linguistic stopword sets, which is
sufficient for TF-IDF weighting purposes.
"""
from __future__ import annotations

import re

ARABIC_STOPWORDS = [
    "في", "من", "إلى", "على", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "الذي", "التي", "الذين", "هو", "هي", "هم", "أنت", "أنا", "نحن",
    "كان", "كانت", "يكون", "لم", "لن", "لا", "ما", "إن", "أن", "إذا",
    "ثم", "أو", "و", "كما", "بعد", "قبل", "عند", "بين", "كل", "بعض",
    "غير", "حتى", "قد", "لقد", "لكن", "أيضا", "هناك", "حيث",
]

URDU_STOPWORDS = [
    "کے", "کی", "کا", "کو", "میں", "سے", "پر", "ہے", "ہیں", "تھا", "تھی",
    "تھے", "یہ", "وہ", "اس", "ان", "ہم", "تم", "آپ", "اور", "یا", "لیکن",
    "اگر", "تو", "کیونکہ", "جو", "جب", "تک", "بھی", "نہیں", "نہ", "ہو",
    "ہوں", "کر", "کرتا", "کرتی", "کرتے", "کیا", "گا", "گی", "گے", "ایک",
]

_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
# Urdu-specific characters not used in standard Arabic (e.g. retroflex/aspirated letters, ۔)
_URDU_MARKER_RE = re.compile(r"[ٹڈڑںھۓے۔]")


def detect_script_stopwords(text: str):
    """
    Returns the appropriate stopword list (or sklearn's built-in 'english'
    string) based on a quick script/character check of the given text.
    """
    if not text:
        return "english"

    sample = text[:2000]
    if _ARABIC_SCRIPT_RE.search(sample):
        # Distinguish Urdu from Arabic using Urdu-only characters/punctuation.
        if _URDU_MARKER_RE.search(sample):
            return URDU_STOPWORDS
        return ARABIC_STOPWORDS

    return "english"
