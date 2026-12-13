"""Small, dependency-free secret patterns for the memory-write guard (S5).

Each pattern needs a label AND a value, so ordinary sentences about passwords ("uses a password
manager") are not blocked. Matching is case-insensitive except where noted.

- password: ``password``/``passwd``/``pwd``/``passcode``/``passphrase``/``密碼``/``密码``/``口令``
  followed by ``:``/``=``/``：`` and a value of >= 3 non-space characters, or by ``is``/``是``/``為``
  and a value that contains a digit or symbol; Chinese labels may be followed directly by a value
  of >= 4 ASCII letters/digits/symbols.
- PIN: ``PIN`` (optionally ``code``/``number``/``碼``) followed by 4-8 digits.
- API key or token: ``api key``/``access token``/``auth token``/``token``/``bearer``/``secret``/
  ``client secret``/``private key`` (also ``金鑰``/``密鑰``/``令牌``) followed by ``:``/``=``/``：``/``is``
  and a value of >= 6 characters, or a well-known key format (``sk-...``, ``ghp_...``, ``github_pat_``,
  ``AKIA...``, ``xox?-...``, ``AIza...``, a PEM private-key header).
- passport number: ``passport``/``護照``/``护照`` (optionally ``no``/``number``/``#``/``號碼``) followed by
  6-9 letters/digits that include a digit.
- identity document number: ``身分證``/``身份證``/``身份证``/``ID card``/``national ID``/``identity card``
  followed by a value of 6-12 letters/digits that include a digit, or an unlabelled Taiwanese
  national-ID shape ``[A-Z][12]\\d{8}`` (case-sensitive).
"""
import re

_SEP_STRONG = r"\s*[:=：]\s*"
_SEP_WORD = r"\s*(?:\bis\b|是|為|为)\s*"

PASSWORD_LABEL = r"(?:\bpass(?:word|wd|code|phrase)s?\b|\bpwd\b|密碼|密码|口令)"
TOKEN_LABEL = (r"(?:\bapi[\s_-]?key\b|\baccess[\s_-]?token\b|\bauth[\s_-]?token\b|\brefresh[\s_-]?token\b|"
               r"\btoken\b|\bbearer\b|\bclient[\s_-]?secret\b|\bsecret(?:[\s_-]?key)?\b|\bprivate[\s_-]?key\b|"
               r"金鑰|密鑰|密钥|令牌)")

SECRET_PATTERNS = (
    ("password", re.compile(PASSWORD_LABEL + _SEP_STRONG + r"[^\s,;，。、]{3,}", re.IGNORECASE)),
    ("password", re.compile(PASSWORD_LABEL + _SEP_WORD + r"(?=[^\s,;，。]*[\d\W_])[^\s,;，。、]{3,}", re.IGNORECASE)),
    ("password", re.compile(r"(?:密碼|密码|口令)\s*[A-Za-z0-9!@#$%^&*._\-]{4,}")),
    ("PIN", re.compile(r"\bPIN\b(?:\s*(?:code|number|no\.?|碼|码))?\s*(?:[:=：#]|\bis\b|是|為)?\s*\d{4,8}(?!\d)",
                       re.IGNORECASE)),
    ("API key or token", re.compile(TOKEN_LABEL + r"(?:" + _SEP_STRONG + r"|\s+(?:is|是|為)\s+|\s+)"
                                    r"(?=[^\s,;，。]*\d)[^\s,;，。、]{6,}", re.IGNORECASE)),
    ("API key or token", re.compile(TOKEN_LABEL + _SEP_STRONG + r"[^\s,;，。、]{6,}", re.IGNORECASE)),
    ("API key or token", re.compile(
        r"\b(?:sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|"
        r"xox[abprs]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z_\-]{30,})|-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("passport number", re.compile(
        r"(?:\bpassport\b|護照|护照)(?:\s*(?:no\.?|number|num|#|號碼|号码|號|号))?\s*[:：#]?\s*"
        r"(?=[A-Z0-9]*\d)[A-Z0-9]{6,9}\b", re.IGNORECASE)),
    ("identity document number", re.compile(
        r"(?:身分證|身份證|身份证|\bID\s*card\b|\bnational\s*ID\b|\bidentity\s*card\b)(?:\s*(?:no\.?|number|號碼|号码|字號))?"
        r"\s*[:：#]?\s*(?=[A-Z0-9]*\d)[A-Z0-9]{6,12}\b", re.IGNORECASE)),
    ("identity document number", re.compile(r"(?<![A-Za-z0-9])[A-Z][12]\d{8}(?![A-Za-z0-9])")),
)


def secret_category(text):
    """Name of the first matching secret category, or ``None``. Never returns the matched text."""
    for category, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            return category
    return None
