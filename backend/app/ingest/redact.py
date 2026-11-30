"""Step 4 of ingestion: the personal details in a resume - find them, remove them.

This module does two jobs that are really one job, which is why they live
together: it knows what an email, a URL, a phone number and a name look like.
Ingestion needs that knowledge twice, in opposite directions.

* `find_email` and `find_name` READ those details, because `candidates`
  stores them - a recruiter has to be able to contact the person.
* `redact` DELETES them, because the embedding must not contain them.

The fairness guardrail from the design doc is the second one. A vector built
from "Fatima Al-Sayed" sits measurably closer to some queries than the same
resume under a different name, and nothing in the pipeline downstream can
undo that - the bias is baked into the number before any ranking happens. So
the name, the email, the phone and the links are replaced with [NAME],
[EMAIL], [PHONE] and [URL] before the text is ever embedded.

Note what this does NOT claim. Removing four fields does not make retrieval
fair; a school name, a visa sentence or a career gap can all carry the same
signal, and this module does not touch them. It removes the identifiers that
are both unambiguous to find and useless for judging a candidate - the cases
where keeping them has a cost and no benefit.

The full text still reaches the recruiter: `candidates.resume_text` is stored
unredacted, and a citation shows the real page. Redaction applies to what the
MODEL sees, not to what the human sees.

Pure functions over strings - no database, no model, no network.

Java comparison: a `Redactor` with a static map of Patterns, plus two
`Optional<String>` finders over the same patterns.
"""

import re

EMAIL_PLACEHOLDER = "[EMAIL]"
URL_PLACEHOLDER = "[URL]"
PHONE_PLACEHOLDER = "[PHONE]"
NAME_PLACEHOLDER = "[NAME]"

# Deliberately looser than RFC 5322, which is unimplementable in a regex and
# would be the wrong target anyway: this has to catch what resumes write, and
# a false positive here costs a redacted token while a miss costs a leaked
# address. Requires a dot in the domain, so "@mentions" are left alone.
EMAIL_RE = re.compile(r"\b[\w.%+-]+@[\w-]+(?:\.[\w-]+)+\b", re.IGNORECASE)

# Scheme-qualified and www-qualified links, plus the profile hosts resumes
# actually carry bare ("linkedin.com/in/...", "github.com/..."). A general
# "domain slash path" pattern is NOT used on purpose: it reads "3.5/5" and
# "CI/CD" as URLs, and a redactor that eats a GPA is worse than one that
# misses an obscure link.
URL_RE = re.compile(
    r"""(?:
          https?://\S+            # http://... or https://...
        | www\.\S+                # www....
        | \b(?:
              linkedin\.com
            | github\.com
            | gitlab\.com
            | bitbucket\.org
            | stackoverflow\.com
            | medium\.com
            | x\.com
            | twitter\.com
          )/\S*
    )""",
    re.IGNORECASE | re.VERBOSE,
)

# A run that COULD be a phone number. The digit count decides, not this
# pattern - see `_looks_like_phone`, which is where the real rule lives.
#
# The optional leading "+" or "(" has to be part of the match, not just
# allowed inside it: starting at the first DIGIT leaves "(555) 123-4567"
# replaced as "([PHONE]", with an orphaned bracket that no longer reads as
# anything. The area-code-in-brackets form is too common to get wrong.
# The optional space belongs INSIDE the prefix group ("+ 44 ..." is written
# that way), never before a bare digit - outside it, the match swallows the
# space in front of the number and "Phone: 555-123-4567" collapses to
# "Phone:[PHONE]".
_PHONE_CANDIDATE_RE = re.compile(r"(?:[+(]\s?)?\d[\d\s()./-]{5,}\d")

# A phone number has at least this many digits. 10 is the floor for a national
# number with its area code, and it is also what keeps a date range out: a
# year pair like "2019-2023" is 8 digits, so it is not a phone and is not
# touched. A shorter number is only accepted with an international "+", which
# makes the intent explicit.
_MIN_PHONE_DIGITS = 10
_MIN_INTERNATIONAL_DIGITS = 7
_MAX_PHONE_DIGITS = 15  # E.164's limit; longer is an account number, not a phone

# Document labels that are shaped exactly like a name - two or three capital
# words, no digits - and are not one. There is no structural way to tell
# "CURRICULUM VITAE" from "MARY STROUSTRUP", because real resumes do print
# the name in capitals, so the only honest answer is to name the handful of
# phrases that are never a person. Getting this wrong is expensive: `redact`
# would replace every occurrence of the label, and "VITAE" would vanish from
# the document along with it.
_NOT_A_NAME = frozenset(
    {
        "curriculum vitae",
        "personal details",
        "personal information",
        "contact details",
        "contact information",
        "professional summary",
        "career summary",
    }
)


def find_email(text: str) -> str | None:
    """The first email address in `text`, or None.

    First rather than all: a resume has one contact address, near the top, and
    anything later is usually a reference's or a company's. `candidates.email`
    is nullable because a resume genuinely may not carry one.
    """
    match = EMAIL_RE.search(text)
    return match.group(0) if match else None


def find_name(text: str) -> str | None:
    """The candidate's name, read from the top of the first page, or None.

    A resume puts the name first, in the largest type, and nothing else in
    that position. So this takes the first non-empty line and then checks it
    LOOKS like a name rather than trusting the position blindly - a resume
    that opens with "CURRICULUM VITAE" or an email address would otherwise
    make that string the name, and `redact` would then replace every
    occurrence of it, which is how a header turns into [NAME] everywhere.

    Returns None when the first line is not name-shaped, which is a real
    outcome and not an error: `candidates.full_name` is NOT NULL, so the
    caller falls back to something it can always produce (the file name).
    """
    for line in text.splitlines():
        candidate = line.strip()
        if candidate:
            return candidate if _looks_like_name(candidate) else None
    return None


def redact(text: str, *, full_name: str | None = None) -> str:
    """Replace emails, URLs, phone numbers and the candidate's name with placeholders.

    ORDER MATTERS, and this is the order:

    1. emails first, because "mary.stroustrup@example.com" contains the name
       and a URL-ish shape; once it is [EMAIL] neither of the later passes can
       half-eat it;
    2. URLs next, for the same reason - "linkedin.com/in/mary-stroustrup"
       carries the name too;
    3. phone numbers;
    4. the name last, over text where every identifier that CONTAINS a name
       has already gone.

    `full_name` is the name to remove, and the caller is expected to pass it:
    the service already knows it, because it reads it for `candidates.full_name`
    (NOT NULL) and falls back to the file name when the resume will not give one.

    OMITTING it does not mean "leave the name in". It means "work it out from
    the text", and `find_name` is called instead. That default is deliberate
    and it is the fail-CLOSED direction: this is a fairness guardrail, and a
    caller who forgets an argument should get over-redaction, never a name
    embedded into a vector where nothing downstream can remove it.

    To genuinely keep the name - redacting only the contact details - pass
    `full_name=""`. That is explicit, greppable, and cannot happen by accident.

    Note what the fallback cannot do. `find_name` reads the FIRST LINE and only
    accepts it if it is name-shaped, so a one-line header like
    "Tony Knuth | tony@example.com | 555-123-4567" gives it nothing: it holds
    an "@" and seven words, which is a contact block, not a name. There is no
    honest way to pick the name out of that line without also eating "Java" or
    a job title, so the name survives a one-argument call on it. That is why
    the parameter exists, and why the service passes it rather than relying on
    this default.
    """
    text = EMAIL_RE.sub(EMAIL_PLACEHOLDER, text)
    text = URL_RE.sub(URL_PLACEHOLDER, text)
    text = _PHONE_CANDIDATE_RE.sub(_replace_if_phone, text)
    if full_name is None:
        full_name = find_name(text)
    if full_name:
        text = _redact_name(text, full_name)
    return text


def _replace_if_phone(match: re.Match[str]) -> str:
    """Substitute [PHONE] only if the matched run really is one.

    A callable passed to `re.sub` is how a decision that a regex cannot make -
    "how many digits are in here?" - gets made without a second pass. Anything
    that fails the test is returned unchanged, so the text is untouched.
    """
    run = match.group(0)
    return PHONE_PLACEHOLDER if _looks_like_phone(run) else run


def _looks_like_phone(run: str) -> bool:
    """Is this run of digits and separators a phone number?

    Counts digits rather than trusting the shape, because the shapes a resume
    uses are unbounded ("+92 300 1234567", "(555) 123-4567", "0300-1234567")
    while the digit count is not. A plain 10-to-15-digit run qualifies; a
    shorter one only with a leading "+".

    What this deliberately rejects: "2019-2023" (8 digits, no plus - a date
    range), "300" and "p99" (too short), and a 20-digit run (an IBAN or an
    account number, which is not what this placeholder claims to be).
    """
    digits = sum(character.isdigit() for character in run)
    if digits > _MAX_PHONE_DIGITS:
        return False
    if run.lstrip().startswith("+"):
        return digits >= _MIN_INTERNATIONAL_DIGITS
    return digits >= _MIN_PHONE_DIGITS


def _looks_like_name(line: str) -> bool:
    """Is this line plausibly a person's name rather than a title or a label?

    Two to four words, each starting with a letter, no digits and no "@". The
    upper bound matters as much as the lower: a line like "Senior Backend
    Engineer at Vantage Health" would otherwise be taken as the name and then
    redacted out of every chunk that mentions the role.
    """
    if "@" in line or any(character.isdigit() for character in line):
        return False
    if line.strip().lower() in _NOT_A_NAME:
        return False
    words = line.split()
    if not 2 <= len(words) <= 4:
        return False
    return all(word[0].isalpha() for word in words)


def _redact_name(text: str, full_name: str) -> str:
    """Replace the full name, then each of its parts, with [NAME].

    The full name goes first and with flexible whitespace, so "Mary
    Stroustrup" and "Mary  Stroustrup" across a line break both become ONE
    [NAME] rather than two.

    Then each part of length 3 or more, on its own. A resume body refers back
    to its owner by first name or surname alone ("Mary led...", a running
    footer with just the surname), and leaving those in defeats the point. The
    3-character floor keeps initials and particles ("de", "bin", "Jr") from
    becoming a pattern that matches half the document.

    This over-redacts: a candidate named Grace loses the word "grace", and
    "Mason" the word "mason". That is the direction to err in for a fairness
    guard - a name leaking into the embedding is the harm being prevented,
    and an odd [NAME] in a sentence costs some retrieval quality at worst.
    Sorted longest-first so a compound surname is consumed whole before its
    pieces are tried.
    """
    parts = [part for part in re.split(r"\s+", full_name.strip()) if part]
    if not parts:
        return text

    full_name = re.compile(r"\b" + r"\s+".join(re.escape(part) for part in parts) + r"\b", re.I)
    text = full_name.sub(NAME_PLACEHOLDER, text)

    for part in sorted(parts, key=len, reverse=True):
        if len(part) < 3:
            continue
        text = re.sub(rf"\b{re.escape(part)}\b", NAME_PLACEHOLDER, text, flags=re.IGNORECASE)

    return text
