"""Skill tagging, tested against strings and against the real corpus.

The tests fall into three groups, and the middle one is the point of the file:

* the tag fires when the word is there;
* the tag does NOT fire when a longer word merely contains it - "JavaScript"
  is not Java, "GitHub" is not Git, and "the rest of the team" is not REST;
* the vocabulary still lines up with the eval set.

Pure strings, no database and no network.
"""

import re

import pytest

from app.ingest.chunking import chunk_resume
from app.ingest.pdf import parse_pdf
from app.ingest.skills import SKILL_PATTERNS, extract_skills
from eval.bullets import GENERIC_SKILLS, SKILL_FOR_QUESTION
from scripts.generate_resumes import GENERATED_PDFS, GENERIC_SKILL_COUNT, RESUME_DIR


def tags(text: str) -> set[str]:
    return set(extract_skills(text))


# --- the tag fires on the word --------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Built the delivery pipeline in GitHub Actions", None),
        ("Consumed from a Kafka topic another team owned", "Kafka"),
        ("Moved our image processing workload onto AWS Lambda and S3", "AWS"),
        ("Tuned Postgres autovacuum on a two-terabyte database", "Postgres"),
        ("Chose HNSW over IVFFlat after measuring recall", None),
        ("Compared pgvector with a managed vector database", "pgvector"),
        ("Deployed to a Kubernetes cluster that another team operated", "Kubernetes"),
        ("Wrote the Terraform module that provisions the staging VPC", "Terraform"),
        ("Designed and shipped a public REST API", "REST"),
        ("Carried the primary on-call pager for a payments service", "On-call"),
        ("Mentored two juniors through their first production change", "Mentoring"),
        ("Moved the codebase from Java 11 to Java 17", "Java"),
    ],
)
def test_a_mentioned_skill_is_tagged(text, expected):
    """Every example is a real line from eval/bullets.py, not an invention.

    Two expect None, and both are deliberate. The HNSW line is about vector
    indexes but names no tag in the vocabulary. The GitHub Actions line is the
    sharper case: it IS a CI/CD pipeline, and it still gets nothing, because
    "GitHub" is not "Git" and mapping a product to a category would make the
    tag mean "does CI/CD" - the inference this module refuses to make. Those
    words are still findable through `content_tsv`.
    """
    found = tags(text)
    if expected is None:
        assert found == set()
    else:
        assert expected in found


def test_a_skills_line_is_tagged_with_everything_on_it():
    line = "Java, Python, SQL, Git, AWS, CI/CD, Kafka, Mentoring, On-call, Postgres, REST, pgvector"
    assert tags(line) == {
        "Java",
        "Python",
        "SQL",
        "Git",
        "AWS",
        "CI/CD",
        "Kafka",
        "Mentoring",
        "On-call",
        "Postgres",
        "REST",
        "pgvector",
    }


def test_a_tag_fires_on_lowercase_prose():
    """ "we run kafka" is still Kafka. Only REST is case-sensitive."""
    assert "Kafka" in tags("we run kafka in production")
    assert "Terraform" in tags("some terraform modules")


def test_mentioning_nothing_gives_an_empty_list():
    """The normal case for most chunks, and why the column defaults to '{}'."""
    assert extract_skills("Enjoys long-distance running and completed a half marathon") == []
    assert extract_skills("") == []


# --- the tag does NOT fire on a substring ---------------------------------


def test_javascript_is_not_java():
    """The lookahead in the Java pattern, which the guide calls out by name.

    Without `(?!\\s*script)` a Java filter returns every front-end CV. Both
    spellings are checked, and the positive case is checked alongside so this
    cannot pass by the pattern simply being broken.
    """
    assert "Java" not in tags("Built the UI in JavaScript and TypeScript")
    assert "Java" not in tags("Strong javascript developer")
    assert "Java" not in tags("Wrote it in Java Script")
    assert "Java" in tags("Ten years of Java")


def test_a_resume_with_both_java_and_javascript_still_gets_java():
    """Measured on a real resume, which listed "Java 8/11/17" and "JavaScript"
    in the same skills block. The lookahead must not suppress the real one."""
    assert "Java" in tags("Java 8/11/17, Python, JavaScript, TypeScript, SQL")


@pytest.mark.parametrize(
    ("text", "not_expected"),
    [
        ("Hosted the repo on GitHub and GitLab", "Git"),
        ("Stored documents in MongoDB rather than NoSQL alternatives", "SQL"),
        ("Attended the lawsuit briefing", "AWS"),
        ("Handled the rest of the backlog after the freeze", "REST"),
        ("The restaurant booking service", "REST"),
        ("Restructured the release process", "REST"),
    ],
)
def test_a_longer_word_containing_a_tag_is_not_tagged(text, not_expected):
    """A tag that fires on a substring is worse than no tag at all: it is a
    filter that silently includes the wrong candidates."""
    assert not_expected not in tags(text)


def test_rest_is_case_sensitive_but_restful_is_not_capital_only():
    assert "REST" in tags("A RESTful API")
    assert "REST" in tags("REST endpoints")
    assert "REST" not in tags("we had no rest that quarter")


def test_sql_fires_inside_pl_sql_where_the_slash_is_a_boundary():
    """Documented behaviour, not an accident: PL/SQL really is SQL."""
    assert "SQL" in tags("Wrote PL/SQL packages for the billing run")
    assert "SQL" in tags("Experience with T-SQL")


def test_every_pattern_uses_a_word_boundary():
    """Structural check: a pattern without `\\b` is the substring bug waiting
    to happen, so no entry may be added without one."""
    for tag, pattern in SKILL_PATTERNS.items():
        assert r"\b" in pattern.pattern, tag


# --- the vocabulary matches the eval set ----------------------------------


def test_every_eval_tag_is_reachable():
    """The eval set names a skill per question and a pool of filler skills.

    If `eval/bullets.py` renames one, this breaks here rather than silently
    producing a corpus whose skills column no longer matches its questions.
    The dependency is in the test on purpose - `app/` must not import `eval/`,
    because tagging has to work on resumes nobody generated.
    """
    expected = set(SKILL_FOR_QUESTION.values()) | set(GENERIC_SKILLS)
    assert expected <= set(SKILL_PATTERNS), sorted(expected - set(SKILL_PATTERNS))


def test_every_tag_matches_its_own_name():
    """A pattern has to find the tag it is named after. Catches a typo in an
    alternation that would otherwise make a tag unreachable forever."""
    for tag, pattern in SKILL_PATTERNS.items():
        assert pattern.search(tag), tag


def test_tags_are_returned_sorted_and_unique():
    text = "Kafka, kafka, AWS, aws, Java, java"
    result = extract_skills(text)
    assert result == sorted(set(result), key=str.lower)


# --- the real corpus ------------------------------------------------------


def test_the_skills_section_of_every_resume_is_tagged():
    """Each generated resume prints a Skills line, so its skills chunk must
    produce tags - if it does not, the regexes have drifted from the data."""
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        chunks = chunk_resume(parse_pdf(path.read_bytes()))
        skills_chunks = [c for c in chunks if c.section == "skills"]
        assert skills_chunks, path.name
        for chunk in skills_chunks:
            assert extract_skills(chunk.content), f"{path.name}: {chunk.content!r}"


def test_no_tag_is_invented_that_is_not_in_the_text():
    """Every tag a chunk gets must be findable in that chunk by its own
    pattern - the property that makes "the word appears" literally true."""
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        for chunk in chunk_resume(parse_pdf(path.read_bytes())):
            for tag in extract_skills(chunk.content):
                assert SKILL_PATTERNS[tag].search(chunk.content), (path.name, tag)


def test_every_tag_the_corpus_can_contain_is_actually_found():
    """Measured, not assumed: the generator prints GENERIC_SKILLS[:4] and no
    more, so Linux, Bash, Maven, JUnit, Agile and Jira appear in NO resume.

    Asserting the whole vocabulary here would be asserting against data that
    does not exist. What must hold is that every tag the corpus really can
    carry - all ten answer skills plus those first four - is found.
    """
    seen: set[str] = set()
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        for chunk in chunk_resume(parse_pdf(path.read_bytes())):
            seen.update(extract_skills(chunk.content))
    reachable = set(SKILL_FOR_QUESTION.values()) | set(GENERIC_SKILLS[:GENERIC_SKILL_COUNT])
    assert reachable <= seen, sorted(reachable - seen)


def test_a_java_only_resume_is_not_matched_by_a_javascript_search():
    """The end-to-end version of the lookahead test, over real extracted PDF
    text rather than a string written for the occasion."""
    pattern = re.compile(r"\bjavascript\b", re.IGNORECASE)
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        text = parse_pdf(path.read_bytes()).text
        if pattern.search(text):
            continue
        assert "Java" in tags(text), path.name
