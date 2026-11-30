"""Step 3 of ingestion: which skills does this chunk MENTION?

Read that word carefully, because it is the whole contract of this module.

A tag means THE WORD APPEARS. It does not mean the candidate has the skill,
is good at it, or has ever used it in anger. "Currently learning Kafka" gets
the Kafka tag. "Consumed from a Kafka topic another team owned" gets it too,
and so does the person who merely lists it. The tag is a cheap, honest,
recall-first filter that narrows thousands of chunks to dozens before the
vector search runs; deciding whether the mention is evidence is the LLM's job,
downstream, with the sentence in front of it.

That split is deliberate and it is what the eval set is built to prove. Every
hard negative carries the SAME tag as the positive it shadows - "has Kafka" is
true of both the producer and the consumer line - so no filter on this column
can separate them. If tagging ever started to mean "has the skill", the eval
would become passable by filtering and would stop measuring retrieval at all.

Pure functions over strings: no database, no model, no network.

Java comparison: a `SkillTagger` holding a static map of compiled Patterns.
"""

import re

# Tag -> the pattern that finds it. The tag is the canonical spelling written
# to `resume_chunks.skills`; the pattern is every way a resume might write it.
#
# Two rules decide each entry:
#
# 1. WORD BOUNDARIES, always. Without `\b`, "Git" matches "GitHub", "SQL"
#    matches "NoSQL", and "AWS" matches "LAWSUIT". A tag that fires on a
#    substring is worse than no tag: it is a filter that quietly includes the
#    wrong candidates.
#
# 2. CASE-INSENSITIVE, except where the acronym collides with an ordinary
#    English word. "REST" is the example that matters: a case-insensitive
#    `\brest\b` tags "the rest of the team handled it", which is a sentence
#    about nothing. So REST matches only in capitals, where it can only be the
#    architecture. Tags whose spelling is unambiguous ("Kafka", "Terraform")
#    stay case-insensitive so "kafka" in lowercase prose still counts.
#
# The vocabulary is intentionally the same 20 names the eval set uses, plus
# Docker. `tests/test_skills.py` asserts that every eval tag is reachable, so
# a rename in `eval/bullets.py` cannot silently stop matching. The dependency
# lives in the test, not here: app code must not import the eval set, because
# this module has to work on resumes nobody generated.
SKILL_PATTERNS: dict[str, re.Pattern[str]] = {
    # The negative lookahead is the whole point: "JavaScript" is not Java, and
    # a Java filter that returns every front-end developer is useless. `\s*`
    # covers the "Java Script" spelling too. Tested directly - see
    # `test_javascript_is_not_java`.
    "Java": re.compile(r"\bjava\b(?!\s*script)", re.IGNORECASE),
    "Python": re.compile(r"\bpython\b", re.IGNORECASE),
    # `\bsql\b` deliberately also fires inside "PL/SQL" and "T-SQL", where the
    # slash and hyphen are word boundaries - those really are SQL. It does not
    # fire inside "MySQL" or "NoSQL", which have no boundary before "SQL";
    # those get their own entry below if you need them.
    "SQL": re.compile(r"\bsql\b", re.IGNORECASE),
    "Bash": re.compile(r"\b(?:bash|shell\s+scripting)\b", re.IGNORECASE),
    # "Git" needs the boundary to stay out of "GitHub" and "GitLab", which are
    # products, not the tool - and both appear in these resumes.
    "Git": re.compile(r"\bgit\b", re.IGNORECASE),
    "Maven": re.compile(r"\bmaven\b", re.IGNORECASE),
    "JUnit": re.compile(r"\bjunit\b", re.IGNORECASE),
    "Agile": re.compile(r"\b(?:agile|scrum)\b", re.IGNORECASE),
    "Jira": re.compile(r"\bjira\b", re.IGNORECASE),
    "Linux": re.compile(r"\b(?:linux|unix)\b", re.IGNORECASE),
    # The spelled-out forms are the same name, not an inference: CI/CD IS
    # "continuous integration". A tool that happens to do CI/CD - Jenkins,
    # GitHub Actions - is NOT tagged here, because that would be reasoning
    # about the technology rather than reading the word. See the note at the
    # bottom of this file.
    "CI/CD": re.compile(
        r"\b(?:ci\s*/\s*cd|ci\s*-\s*cd|cicd|continuous\s+(?:integration|delivery|deployment))\b",
        re.IGNORECASE,
    ),
    "Kafka": re.compile(r"\bkafka\b", re.IGNORECASE),
    "AWS": re.compile(r"\b(?:aws|amazon\s+web\s+services)\b", re.IGNORECASE),
    "Postgres": re.compile(r"\bpostgres(?:ql)?\b", re.IGNORECASE),
    # Lowercase by convention, and the tag keeps that spelling, but the
    # pattern still matches "PGVector" because a resume may capitalise it.
    "pgvector": re.compile(r"\bpgvector\b", re.IGNORECASE),
    "Kubernetes": re.compile(r"\b(?:kubernetes|k8s)\b", re.IGNORECASE),
    "Terraform": re.compile(r"\bterraform\b", re.IGNORECASE),
    "Docker": re.compile(r"\bdocker\b", re.IGNORECASE),
    # Capitals only. See rule 2 above: `\brest\b` is an English word.
    # "RESTful" and "REST API" both match; "the rest of the backlog" does not.
    "REST": re.compile(r"\bREST(?:ful)?\b"),
    # The hyphen is optional because all three spellings are common, and
    # "oncall" appears in real job titles.
    "On-call": re.compile(r"\bon[\s-]?call\b", re.IGNORECASE),
    # The stem, not the exact word: "Mentored two juniors" is the same claim
    # as "Mentoring". Still just a word match - whether the mentoring was any
    # good is not something a regex can know.
    "Mentoring": re.compile(r"\bmentor(?:s|ed|ing|ship)?\b", re.IGNORECASE),
}


def extract_skills(text: str) -> list[str]:
    """Every tag whose pattern appears in `text`, sorted, without duplicates.

    Sorted rather than in pattern order, because this list goes into
    `resume_chunks.skills` and an array whose order depends on a dict literal
    makes two identical chunks compare unequal. Case-insensitive sort, so
    "pgvector" files with the letters and not after "Z".

    Returns a list, not a set: it is written straight to an ARRAY(Text)
    column, and `[]` for a chunk that mentions nothing is the normal case -
    the column is NOT NULL with an empty-array default precisely so that
    `skills @> ARRAY['Kafka']` never has to reason about NULL.
    """
    return sorted(
        (tag for tag, pattern in SKILL_PATTERNS.items() if pattern.search(text)),
        key=str.lower,
    )


# A note on what is deliberately NOT here, so the next person does not "fix"
# it by accident:
#
# These resumes say "Built the delivery pipeline in GitHub Actions" and never
# write "CI/CD" in the body - the phrase appears only in the Skills line. So
# the CI/CD tag lands on the skills chunk, not on the chunk holding the
# evidence. That is correct under this module's contract, and it is not a hole
# in retrieval: the keyword half of hybrid search reads `content_tsv`, which
# is generated from the text, so "GitHub Actions" is findable by the words it
# actually uses. Mapping a product to a category here would make the tag mean
# "does CI/CD", which is the inference this module refuses to make.
