"""Resume ingestion: PDF in, embedded chunks out.

Each module here does one step and knows nothing about the database. Only
`service.py` touches a session, so every other piece is testable with no
Postgres and no network.
"""
