"""Alembic environment. Java comparison: Flyway's config, but it is real code.

Three deliberate changes from the generated template:

1. The database URL comes from app.config (one source of truth), NOT from
   alembic.ini. A URL in the .ini would mean committing a password.
2. target_metadata points at our Base, so `alembic revision --autogenerate`
   can diff the models against the live database.
3. asyncio.run gets our selector loop factory. Without it, migrations die on
   Windows with "Psycopg cannot use the 'ProactorEventLoop'" - the same trap
   as the app itself.
"""

import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context
from app.config import get_settings
from app.loops import selector_loop_factory

# Importing the models is what populates Base.metadata. Miss this and
# autogenerate cheerfully reports "no changes detected" and drops nothing.
from app.models import Base, include_name

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Inject the real URL over whatever placeholder alembic.ini holds.
config.set_main_option("sqlalchemy.url", get_settings().database_url)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of running it: `alembic upgrade head --sql`."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # Without this, Alembic ignores a column whose TYPE changed.
        compare_type=True,
        compare_server_default=True,
        # LangGraph's checkpointer owns its own tables; see app.models.
        include_name=include_name,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        # NullPool: a migration is one short-lived connection. Pooling it is
        # pointless and keeps the process alive at the end.
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations(), loop_factory=selector_loop_factory())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
