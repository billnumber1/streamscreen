"""Decide whether a recognised line of text contains personal / doxable information."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

I = re.IGNORECASE


def _digits(s: str) -> int:
    return sum(c.isdigit() for c in s)


def _luhn(num: str) -> bool:
    d = [int(c) for c in num if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    s = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x *= 2
            if x > 9:
                x -= 9
        s += x
    return s % 10 == 0


def _iban_ok(s: str) -> bool:
    s = re.sub(r"\s", "", s).upper()
    if not 15 <= len(s) <= 34:
        return False
    r = s[4:] + s[:4]
    try:
        return int("".join(str(int(c, 36)) for c in r)) % 97 == 1
    except ValueError:
        return False


def _ipv4_ok(m: str) -> bool:
    parts = m.split(".")
    if len(parts) != 4 or any(not p.isdigit() or int(p) > 255 for p in parts):
        return False
    return not (m.startswith("127.") or m == "0.0.0.0" or m.startswith("255.255."))


def _phone_ok(m: str) -> bool:
    return 9 <= _digits(m) <= 15


def _secret_ok(m: str) -> bool:
    return (any(c.islower() for c in m) and any(c.isupper() for c in m)
            and any(c.isdigit() for c in m))


# name -> list of (regex, validator or None)
DETECTORS: dict[str, list[tuple[re.Pattern, object]]] = {
    # deliberately loose: also catches half-typed addresses ("jane.doe@gm") and user@host prompts
    "email": [(re.compile(r"[\w.+%-]+\s?@\s?[\w-]+", I), None)],
    "phone": [
        (re.compile(r"\+\s?\d[\d\s().-]{7,20}\d"), _phone_ok),
        (re.compile(r"\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), _phone_ok),
        (re.compile(r"\b0\d{2,4}[\s-]?\d{6,8}\b"), _phone_ok),
    ],
    "ipv4": [(re.compile(r"\b\d{1,3}(?:\s?\.\s?\d{1,3}){3}\b"),
              lambda m: _ipv4_ok(re.sub(r"\s", "", m)))],
    "ipv6": [(re.compile(r"\b(?:[0-9a-f]{1,4}:){2,7}:?[0-9a-f]{1,4}\b", I),
              lambda m: m.count(":") >= 3 and bool(re.search(r"[a-f]|\d{3}", m, I)))],
    "mac": [(re.compile(r"\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b", I), None)],
    "credit_card": [(re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), _luhn)],
    "iban": [(re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}\b"), _iban_ok)],
    "ssn": [
        (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), None),       # US SSN
        (re.compile(r"\b\d{5}-\d{7}-\d\b"), None),          # PK CNIC
    ],
    "api_key": [
        (re.compile(r"\b(?:sk|pk|rk)[-_](?:live|test|proj|ant)?[-_]?[A-Za-z0-9_-]{16,}"), None),
        (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_\w{20,}"), None),
        (re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"), None),
        (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), None),
        (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"), None),
        (re.compile(r"\b(?:glpat|hf|npm|pypi)[-_][A-Za-z0-9_-]{16,}"), None),
        (re.compile(r"PRIVATE KEY"), None),
        (re.compile(r"\b(?:password|passwd|pwd|passphrase|secret|token|api[_ -]?key|"
                    r"auth|bearer|stream[_ ]?key|client[_ ]?secret)\b\s*[:=]\s*\S+", I), None),
        (re.compile(r"\bbearer\s+[A-Za-z0-9._-]{12,}", I), None),
    ],
    "jwt": [(re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}"), None)],
    "street_address": [
        (re.compile(r"\b\d{1,5}[a-z]?,?\s+(?:[\w'.-]+\s+){0,4}(?:street|st|avenue|ave|road|rd|"
                    r"boulevard|blvd|lane|ln|drive|dr|court|ct|way|place|pl|terrace|crescent|"
                    r"close|highway|hwy|block|sector|phase|colony|town|society)\b\.?", I), None),
        (re.compile(r"\b(?:house|flat|apartment|apt|plot|suite)\s*(?:no\.?|#|number)?\s*\d+", I), None),
        (re.compile(r"\bp\.?\s?o\.?\s?box\s*\d+", I), None),
        (re.compile(r"\b(?:zip|postal|post)\s*code\b\s*[:#]?\s*\w+", I), None),
    ],
    "crypto_wallet": [
        (re.compile(r"\b0x[a-fA-F0-9]{40}\b"), None),
        (re.compile(r"\b(?:bc1|[13])[a-zA-HJ-NP-Z0-9]{25,39}\b"), _secret_ok),
    ],
    "long_secret": [(re.compile(r"[A-Za-z0-9+/_-]{28,}={0,2}"), _secret_ok)],
    "coordinates": [(re.compile(r"-?\b\d{1,2}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}\b"), None)],
}


# Arabic-script letter variants -> one form (Arabic vs Urdu yeh/kaf/heh, hamza seats), so a
# denylisted Urdu name matches what the Arabic-script OCR model writes
_AR_FOLD = str.maketrans({"ى": "ی", "ي": "ی", "ئ": "ی", "ے": "ی", "ۓ": "ی",
                          "ك": "ک", "ه": "ہ", "ھ": "ہ", "ة": "ہ", "ۀ": "ہ",
                          "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و"})
_AR_MARKS = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")  # diacritics, tatweel


def _norm(s: str) -> str:
    s = _AR_MARKS.sub("", s.translate(_AR_FOLD)).lower()
    s = re.sub(r"[^0-9a-z@.À-￿]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class PIIMatcher:
    detectors: list[str] = field(default_factory=lambda: list(DETECTORS))
    denylist: list[str] = field(default_factory=list)
    fuzzy_threshold: int = 88
    prefix_ratio: float = 0.6        # a typed prefix this long (of a denylist term) already counts
    extra_patterns: list[str] = field(default_factory=list)

    def __post_init__(self):
        unknown = set(self.detectors) - set(DETECTORS)
        if unknown:
            raise ValueError(f"unknown PII detectors: {sorted(unknown)}")
        self._rules = [(n, rx, v) for n in self.detectors for rx, v in DETECTORS[n]]
        self._rules += [("custom", re.compile(p, I), None) for p in self.extra_patterns]
        self._deny = [(_norm(t), _norm(t).replace(" ", "")) for t in self.denylist if _norm(t)]

    @classmethod
    def from_config(cls, cfg: dict) -> "PIIMatcher":
        p = cfg["pii"]
        return cls(detectors=p["detectors"], denylist=p.get("denylist") or [],
                   fuzzy_threshold=p.get("fuzzy_threshold", 88),
                   extra_patterns=p.get("extra_patterns") or [])

    def reasons(self, text: str) -> list[str]:
        """Return the names of the rules that flag `text` (empty = not sensitive)."""
        out = []
        for name, rx, valid in self._rules:
            for m in rx.finditer(text):
                if valid is None or valid(m.group(0)):
                    out.append(name)
                    break
        if self._deny:
            n = _norm(text)
            n_ns = n.replace(" ", "")
            for term, term_ns in self._deny:
                if term in n or (len(term_ns) >= 4 and term_ns in n_ns):
                    out.append("denylist")
                    break
                k = max(4, int(len(term_ns) * self.prefix_ratio + 0.999))
                if len(term_ns) > k and term_ns[:k] in n_ns:
                    out.append("denylist-prefix")
                    break
                if len(term_ns) >= 4 and len(n_ns) >= 0.8 * len(term_ns):
                    if (fuzz.partial_ratio(term, n) >= self.fuzzy_threshold
                            or fuzz.partial_ratio(term_ns, n_ns) >= self.fuzzy_threshold):
                        out.append("denylist~")
                        break
        return out

    def is_sensitive(self, text: str) -> bool:
        return bool(self.reasons(text))
