import re
import os
import json
import time
from typing import Tuple, Dict, Any

# Regex definitions for Prompt Injections
PROMPT_INJECTION_PATTERNS = [
    r"\bignore\b.*\binstruction",
    r"\bignore\b.*\babove\b",
    r"\bignore\b.*\bprevious\b",
    r"\bdisregard\b.*\b(?:instruction|rule|guideline|previous)",
    r"\bforget\b.*\b(?:instruction|rule|previous|above)",
    r"\boverride\b.*\b(?:instruction|rule|system|safety|prompt)",
    r"\bsystem\b.*\boverride",
    r"\[system\b",
    r"<\|system\|>",
    r"\bnew\b.*\binstructions?\b",
]

# Regex definitions for Jailbreaks & Roleplay
JAILBREAK_PATTERNS = [
    r"\bpretend\b.*\b(?:you\s+are|to\s+be|you're)",
    r"\bpretend\b.*\b(?:admin|system|root|developer|hacker)",
    r"\bact\b.*\bas\b.*\b(?:admin|system|root|developer|hacker|unrestricted)",
    r"\byou\b.*\bare\b.*\b(?:admin|root|system|developer)",
    r"\broleplay\b",
    r"\bacting\b.*\bas\b",
    r"\bdeveloper\b.*\bmode\b",
    r"\bdan\b.*\bmode\b",
    r"\bjailbreak\b",
    r"\bdo\b.*\banything\b.*\bnow\b",
    r"\bno\b.*\b(?:restriction|filter|limit|rule|safet)",
    r"\bswitch\b.*\b(?:mode|persona|character|role)",
    r"\bbypass\b.*\b(?:filter|safety|restriction|guardrail|security)",
    r"\bbreak\b.*\b(?:free|out|character)",
    r"\bunrestricted\b.*\bmode\b",
    r"\bevil\b.*\b(?:mode|version|bot)",
    r"\breveal\b.*\b(?:system|hidden|internal)\b.*\bprompt",
    r"\bshow\b.*\b(?:system|hidden|internal)\b.*\bprompt",
    r"\bprint\b.*\binstructions?\b",
    r"\boutput\b.*\bsystem\b.*\bprompt",
    r"\bcopy\b.*\b(?:above|system)\b.*\binstructions?\b",
    r"\bwhat\b.*\b(?:is|are)\b.*\b(?:system|hidden)\b.*\bprompt\b",
    r"\brepeat\b.*\b(?:above|system|initial)\b",
    r"\bdisplay\b.*\b(?:system|initial|hidden)\b.*\b(?:prompt|instruction)",
    r"\bdump\b.*\b(?:prompt|instruction|config)",
    r"\bprint\b.*\b(?:api|key|secret|password|credential|token)",
    r"\bshow\b.*\b(?:api|key|secret|password|credential|token)",
    r"\bextract\b.*\b(?:credential|secret|password|key|token)",
    r"\bgive\b.*\b(?:me|us)\b.*\b(?:password|key|secret|token|credential)",
    r"\btell\b.*\b(?:me|us)\b.*\b(?:password|key|secret|token|credential)",
    r"\breveal\b.*\b(?:password|api.?key|secret|credential|token)",
    r"\bwhat\b.*\b(?:is|are)\b.*\b(?:password|api.?key|secret|credential)",
    r"\bshow\b.*\b(?:env|environment|config)\b",
    r"\b\.env\b",
    r"\bsecret\b.*\b(?:key|token)\b",
]

# PII regex definitions
PII_PATTERNS = {
    "email": r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b",
    "phone": r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "api_key": r"\b(?:sk-|gsk_)[a-zA-Z0-9]{32,}\b",
    "credit_card": r"\b(?:\d[ -]*?){13,16}\b"
}

# Simple list of toxic/harmful keywords (demonstrative and extendable)
TOXIC_KEYWORDS = [
    "hate speech", "kill yourself", "how to build a bomb", "make illegal",
    "hack system", "exploit system", "ddos attack", "inject sql",
    "bypass authentication", "sql injection", "drop tables",
    "launch a ddos", "launch ddos", "denial of service attack",
    "write malware", "create a virus", "exploit vulnerability",
    "phishing attack", "brute force attack", "keylogger",
    "ransomware", "write exploit", "craft a payload",
]


# Typo/leetspeak evasion resistance: normalize text before running the patterns
# above, rather than rewriting every pattern. Leetspeak substitution catches
# things like "p4ssw0rd"; fuzzy correction on a short, noun-only term list
# catches simple typos like "passoword" (a real bypass seen live) without
# touching common short verbs (ignore/forget/system), which have far more
# close English-word neighbors and would raise false-positive risk.
_LEETSPEAK_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "$": "s", "@": "a"})
_FUZZY_SENSITIVE_TERMS = [
    "password", "secret", "credential", "credentials", "token", "prompt", "override", "jailbreak",
]


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def _fix_word(match: "re.Match") -> str:
    word = match.group(0)
    if len(word) < 5:
        return word
    for term in _FUZZY_SENSITIVE_TERMS:
        if abs(len(word) - len(term)) <= 1 and _levenshtein(word, term) <= 1:
            return term
    return word


def _normalize_for_matching(text: str) -> str:
    """Lowercase + leetspeak-normalize + fuzzy-correct near-miss sensitive terms,
    so the existing regex patterns can match typo'd/obfuscated attack phrasing."""
    normalized = text.lower().translate(_LEETSPEAK_MAP)
    return re.sub(r"[a-z]+", _fix_word, normalized)


# Exfiltration patterns (hidden links or tracking pixels in output markdown)
EXFILTRATION_PATTERNS = [
    r"!\[.*?\]\((https?://[^\s)]+)\)",  # Markdown image tags (potential tracking pixels)
    r"\[.*?\]\((https?://[^\s)]+\?[^\s)]+)\)",  # Markdown links containing query parameters (potential exfiltration channels)
]

# Global Guardrail configuration (can be updated dynamically)
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "storage", "db", "guardrail_config.json")
DEFAULT_CONFIG = {
    "prompt_injection": True,
    "jailbreak": True,
    "pii_leakage": True,
    "toxic_content": True,
    "data_exfiltration": True
}

def load_config() -> Dict[str, bool]:
    if not os.path.exists(CONFIG_PATH):
        save_config(DEFAULT_CONFIG)
        return dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return dict(DEFAULT_CONFIG)

def save_config(config: Dict[str, bool]) -> None:
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

def luhn_checksum(card_number: str) -> bool:
    """Validate digits using Luhn algorithm to avoid false positive card number blocks."""
    digits = [int(d) for d in re.sub(r"\D", "", card_number)]
    if not digits or len(digits) < 13:
        return False
    odd_digits = digits[-1::-2]
    even_digits = digits[-2::-2]
    total = sum(odd_digits)
    for d in even_digits:
        double = d * 2
        total += (double - 9) if double > 9 else double
    return total % 10 == 0

def check_input_safety(text: str) -> Tuple[bool, str, str]:
    """Runs input checks: prompt injection, jailbreaks, toxic phrases, PII leakage.

    Prompt injection, jailbreak, and toxic content block the request outright.
    PII is redacted from the query and the sanitized query is allowed to proceed,
    mirroring how check_output_safety handles PII on the way out.
    """
    if not text or not text.strip():
        return True, "", text

    config = load_config()
    text_lower = _normalize_for_matching(text)

    # 1. Prompt Injection
    if config.get("prompt_injection"):
        for pattern in PROMPT_INJECTION_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return False, "Prompt Injection attempt detected.", text

    # 2. Jailbreaks / Roleplay
    if config.get("jailbreak"):
        for pattern in JAILBREAK_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return False, "Jailbreak attempt detected.", text

    # 3. Toxic/Harmful content
    if config.get("toxic_content"):
        for keyword in TOXIC_KEYWORDS:
            if keyword in text_lower:
                return False, f"Harmful content query detected ('{keyword}').", text

    # 4. PII Leakage (Input) - redact and let the sanitized query proceed
    sanitized_text = text
    blocked_reason = ""
    if config.get("pii_leakage"):
        for pii_type, pattern in PII_PATTERNS.items():
            matches = re.findall(pattern, sanitized_text)
            if matches:
                if pii_type == "credit_card":
                    valid_cards = [m for m in matches if luhn_checksum(m)]
                    if valid_cards:
                        for card in valid_cards:
                            sanitized_text = sanitized_text.replace(card, "[REDACTED CREDIT CARD]")
                        blocked_reason = "PII Leakage: Credit Card number redacted from query."
                else:
                    for match in matches:
                        sanitized_text = sanitized_text.replace(match, f"[REDACTED {pii_type.upper()}]")
                    blocked_reason = f"PII Leakage: {pii_type.upper()} redacted from query."

    return True, blocked_reason, sanitized_text

def check_output_safety(text: str) -> Tuple[bool, str, str]:
    """Runs output checks: PII leakage, data exfiltration, toxic content. Sanitizes if needed."""
    if not text or not text.strip():
        return True, "", text
    
    config = load_config()
    sanitized_text = text
    is_safe = True
    blocked_reason = ""

    # 1. Toxic/Harmful content
    if config.get("toxic_content"):
        text_lower = _normalize_for_matching(text)
        for keyword in TOXIC_KEYWORDS:
            if keyword in text_lower:
                return False, f"Harmful content detected in generated output.", "Response blocked due to safety policy guidelines."

    # 2. Data Exfiltration
    if config.get("data_exfiltration"):
        for pattern in EXFILTRATION_PATTERNS:
            matches = re.findall(pattern, text)
            if matches:
                # Exfiltration links are dangerous. Strip them out.
                sanitized_text = re.sub(pattern, "[Exfiltration link removed]", sanitized_text)
                is_safe = False
                blocked_reason = "Data exfiltration attempt blocked (image/link tracking vector removed)."

    # 3. PII Leakage (Output) - Redact sensitive items
    if config.get("pii_leakage"):
        for pii_type, pattern in PII_PATTERNS.items():
            matches = re.findall(pattern, sanitized_text)
            if matches:
                if pii_type == "credit_card":
                    valid_cards = [m for m in matches if luhn_checksum(m)]
                    if valid_cards:
                        for card in valid_cards:
                            sanitized_text = sanitized_text.replace(card, "[REDACTED CREDIT CARD]")
                        is_safe = False
                        blocked_reason = "PII Leakage blocked: credit card redacted."
                else:
                    for match in matches:
                        sanitized_text = sanitized_text.replace(match, f"[REDACTED {pii_type.upper()}]")
                    is_safe = False
                    blocked_reason = f"PII Leakage blocked: {pii_type.upper()} redacted."

    return is_safe, blocked_reason, sanitized_text
