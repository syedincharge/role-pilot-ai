"""Redaction, and the two finders that share its patterns.

The hard cases here are all false positives, because that is where a redactor
does damage: a date range is not a phone number, "CI/CD" is not a URL, and a
GPA is not either. A missed obscure link costs little; a redactor that eats
the content costs the retrieval it was supposed to protect.
"""

import re

import pytest

from app.ingest.pdf import parse_pdf
from app.ingest.redact import (
    find_email,
    find_name,
    redact,
)
from scripts.generate_resumes import GENERATED_PDFS, RESUME_DIR

# --- emails ---------------------------------------------------------------


def test_an_email_is_replaced():
    assert redact("Reach me at tony.knuth@example.com today") == "Reach me at [EMAIL] today"


@pytest.mark.parametrize(
    "address",
    [
        "tony.knuth@example.com",
        "tony+jobs@example.co.uk",
        "t.knuth99@mail.example.org",
        "TONY@EXAMPLE.COM",
    ],
)
def test_email_shapes_resumes_actually_use(address):
    assert redact(f"contact: {address}") == "contact: [EMAIL]"


def test_an_at_mention_without_a_domain_is_not_an_email():
    """A dot in the domain is required, so "@channel" survives."""
    assert "[EMAIL]" not in redact("Raised it with @backend in the channel")


def test_find_email_returns_the_first_address():
    text = "Tony Knuth\ntony@example.com\nReferee: boss@other.com"
    assert find_email(text) == "tony@example.com"


def test_find_email_returns_none_when_there_is_none():
    assert find_email("Tony Knuth\nBackend Engineer") is None


# --- URLs -----------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/tony",
        "http://example.com",
        "www.example.com/tony",
        "linkedin.com/in/tony-knuth",
        "github.com/tonyknuth",
    ],
)
def test_a_link_is_replaced(url):
    assert redact(f"Portfolio: {url}") == "Portfolio: [URL]"


@pytest.mark.parametrize(
    "text",
    [
        "Built the CI/CD pipeline from scratch",
        "Scored 3.5/5 on the internal review",
        "Cut p99 latency by 40%",
        "Worked with PL/SQL and T-SQL",
        "Reduced load 2/3 in one quarter",
    ],
)
def test_a_slash_in_ordinary_text_is_not_a_url(text):
    """Why there is no general "domain slash path" pattern: it reads all of
    these as links, and a redactor that eats a GPA or "CI/CD" destroys the
    very signal the pipeline is searching for."""
    assert redact(text) == text


# --- phone numbers --------------------------------------------------------


@pytest.mark.parametrize(
    "number",
    [
        "+92 300 1234567",
        "+44 7700 900123",
        "(555) 123-4567",
        "555-123-4567",
        "0300 1234567",
        "+1-202-555-0143",
    ],
)
def test_a_phone_number_is_replaced(number):
    assert redact(f"Phone: {number}") == "Phone: [PHONE]"


@pytest.mark.parametrize(
    "text",
    [
        "Oct 2023 - Present",
        "Nov 2019 - Oct 2023",
        "2019-2023",
        "BEng Software Engineering, Ironbridge University, 2013",
        "Served 300 external customers",
        "Cut the job from two hours to 20 minutes",
        "Moved the codebase from Java 11 to Java 17",
        "Tuned work_mem on a 2 terabyte database",
    ],
)
def test_ordinary_numbers_are_not_phone_numbers(text):
    """The date range is the dangerous one: "2019-2023" is eight digits with a
    separator, which every naive phone regex matches. Employment dates appear
    in every resume, so getting this wrong would redact all of them."""
    assert redact(text) == text


def test_a_run_too_long_to_be_a_phone_is_left_alone():
    """20 digits is an account number or an IBAN. [PHONE] would be a lie, and
    silently deleting it is worse than leaving it for a human to notice."""
    text = "Reference 12345678901234567890 on the invoice"
    assert redact(text) == text


def test_a_short_number_needs_an_international_prefix():
    assert redact("call 1234567") == "call 1234567"
    assert redact("call +1234567") == "call [PHONE]"


# --- names ----------------------------------------------------------------


def test_the_full_name_is_replaced():
    redacted = redact("Tony Knuth led the migration", full_name="Tony Knuth")
    assert redacted == "[NAME] led the migration"


def test_each_part_of_the_name_is_replaced_on_its_own():
    """A resume refers back to its owner by first name or surname alone, and a
    running footer often carries just the surname."""
    text = redact("Tony joined in 2019. Knuth then led payments.", full_name="Tony Knuth")
    assert "Tony" not in text
    assert "Knuth" not in text
    assert text.count("[NAME]") == 2


def test_the_name_is_replaced_whatever_its_case():
    assert "knuth" not in redact("signed off by KNUTH", full_name="Tony Knuth").lower()


def test_a_name_split_across_whitespace_becomes_one_placeholder():
    assert redact("Tony   Knuth", full_name="Tony Knuth") == "[NAME]"


def test_a_short_name_part_is_not_used_as_a_pattern():
    """ "de" or an initial would match half the document, so parts under three
    characters are only redacted as part of the full name."""
    text = redact("Jan de Vries reviewed the design decision", full_name="Jan de Vries")
    assert text.startswith("[NAME]")
    assert "design decision" in text


def test_redaction_works_without_a_name():
    """A resume whose first line is not name-shaped gives us no name. The
    other three identifiers must still go."""
    text = redact("CURRICULUM VITAE\ntony@example.com\n+92 300 1234567")
    assert text == "CURRICULUM VITAE\n[EMAIL]\n[PHONE]"


def test_a_forgotten_name_argument_still_redacts_the_name():
    """Omitting `full_name` means "work it out", not "leave it in".

    The fail-closed default. A caller that forgets the argument must not put a
    name into an embedding, because nothing downstream can take it back out.
    """
    text = redact("Tony Knuth\nBackend Engineer\ntony@example.com\nTony led the rewrite.")
    assert "Knuth" not in text
    assert "Tony" not in text
    assert "led the rewrite." in text


def test_the_name_can_be_kept_on_purpose():
    """The explicit opt-out, so "keep the name" cannot happen by accident."""
    text = redact("Tony Knuth\ntony@example.com", full_name="")
    assert text == "Tony Knuth\n[EMAIL]"


def test_a_single_line_contact_header_defeats_the_fallback():
    """The honest limit of the default, and why the parameter exists.

    "Tony Knuth | tony@example.com | 555-123-4567" is one line holding an "@"
    and seven words. `find_name` refuses it - correctly, since guessing which
    two words are the name would also let it eat a job title or "Java" - so
    the name survives a one-argument call and only the caller can remove it.
    """
    header = "Tony Knuth | tony@example.com | 630-915-3743 | Java, Kafka"
    assert "Tony Knuth" in redact(header)
    assert "Tony Knuth" not in redact(header, full_name="Tony Knuth")


# --- find_name ------------------------------------------------------------


@pytest.mark.parametrize(
    "line", ["Tony Knuth", "Mary Stroustrup", "Grace Brewster Hopper", "Jan de Vries"]
)
def test_find_name_reads_the_first_line(line):
    assert find_name(f"{line}\nBackend Engineer\n") == line


@pytest.mark.parametrize(
    "line",
    [
        "CURRICULUM VITAE",
        "RESUME",
        "tony@example.com",
        "Senior Backend Engineer at Vantage Health Limited",
        "Backend Engineer 2019",
    ],
)
def test_find_name_refuses_a_line_that_is_not_name_shaped(line):
    """Returning the wrong string here is the expensive failure: `redact`
    would then replace every occurrence of it, so a job title in the header
    turns into [NAME] throughout the document."""
    assert find_name(f"{line}\nTony Knuth\n") is None


def test_find_name_skips_leading_blank_lines():
    assert find_name("\n\n  Tony Knuth  \nBackend Engineer") == "Tony Knuth"


def test_find_name_returns_none_for_empty_text():
    assert find_name("") is None
    assert find_name("\n\n  \n") is None


# --- order of operations --------------------------------------------------


def test_an_email_containing_the_name_becomes_one_email_placeholder():
    """Why emails are redacted before names: the address CONTAINS the name, so
    redacting the name first would leave "[NAME].[NAME]@example.com" - still
    an identifier, and no longer matchable as an email."""
    assert redact("mary.stroustrup@example.com", full_name="Mary Stroustrup") == "[EMAIL]"


def test_a_profile_url_containing_the_name_becomes_one_url_placeholder():
    assert redact("linkedin.com/in/mary-stroustrup", full_name="Mary Stroustrup") == "[URL]"


def test_everything_at_once():
    header = (
        "Mary Stroustrup\n"
        "Senior Backend Engineer - mary.stroustrup@example.com - +44 7700 900123\n"
        "linkedin.com/in/mary-stroustrup\n"
        "Mary led the payments rewrite in 2019."
    )
    text = redact(header, full_name="Mary Stroustrup")
    assert "Stroustrup" not in text
    assert "mary" not in text.lower()
    assert "7700" not in text
    assert "linkedin" not in text
    assert "led the payments rewrite in 2019." in text


def test_redaction_is_idempotent():
    """Running it twice must not nest or mangle the placeholders - the service
    may redact text that has already been through here."""
    once = redact("Tony Knuth, tony@example.com, +92 300 1234567", full_name="Tony Knuth")
    assert redact(once, full_name="Tony Knuth") == once


# --- the real corpus ------------------------------------------------------


def test_no_generated_resume_leaks_its_email_after_redaction():
    """Every generated resume carries "first.last@example.com" in its header."""
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        text = parse_pdf(path.read_bytes()).text
        assert "@example.com" in text, f"{path.name} has no email to redact"
        assert "@example.com" not in redact(text, full_name=find_name(text))


def test_every_generated_resume_yields_a_name_and_an_email():
    """What `candidates.full_name` (NOT NULL) and `candidates.email` need."""
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        text = parse_pdf(path.read_bytes()).text
        name = find_name(text)
        assert name is not None, path.name
        assert find_email(text) is not None, path.name
        # The file name is built from the person's name, so they must agree.
        stem = path.stem.split("-", 1)[1].replace("-", " ")
        assert stem == name.lower(), (path.name, name)


def test_redaction_removes_the_name_from_every_generated_resume():
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        text = parse_pdf(path.read_bytes()).text
        name = find_name(text)
        assert name is not None
        redacted = redact(text, full_name=name)
        for part in name.split():
            # As a WORD, not a substring. "Erna" lives inside "external" and
            # "Ada" inside "Adaptive"; the patterns use  precisely so those
            # survive, and a substring assertion here would demand the bug.
            leaked = re.search(rf"{re.escape(part)}", redacted, re.IGNORECASE)
            assert leaked is None, (path.name, part, redacted[:200])


def test_redaction_does_not_remove_the_employment_dates():
    """The whole corpus, as a guard against the date-range false positive.

    Every resume prints "Mon YYYY - Mon YYYY" for each job. If the phone rule
    ever loosened, this is what would catch it.
    """
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        text = parse_pdf(path.read_bytes()).text
        redacted = redact(text, full_name=find_name(text))
        assert "[PHONE]" not in redacted, path.name
        for year in ("2013", "2019", "2023"):
            if year in text:
                assert year in redacted, (path.name, year)
