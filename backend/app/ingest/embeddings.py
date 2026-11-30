"""Step 5 of ingestion: turn chunk text into vectors.

This is the only module in the pipeline that talks to the network, and it is
the only step that costs money. Both facts shape it:

* it is defined as a PROTOCOL with two implementations, so every test above
  this layer runs against `FakeEmbedder` with no key, no network and no bill;
* it retries only the failures a retry can fix, and gives up loudly on the
  rest, because a wrong key retried three times is three times the latency and
  the same error.

Java comparison: an `EmbeddingClient` interface with an HTTP implementation and
a stub, except that `Protocol` needs no `implements` clause - see below.
"""

import asyncio
import hashlib
import random
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import httpx

from app.config import get_settings
from app.models import EMBEDDING_DIMENSIONS

# Attempts, not retries: 3 means the first call plus two more. Small on
# purpose. An embedding call sits inside an upload the recruiter is waiting on,
# so the budget is a few seconds of patience, not a few minutes of it.
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 0.5

# Status codes worth trying again. 429 is "too fast, slow down" and every 5xx
# is the provider's problem, not ours - both are different on the next call.
# Everything else (400 bad request, 401 bad key, 404 wrong model) will fail
# identically forever, and retrying it only hides the real error behind a
# delay. See `_is_retryable`.
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class EmbeddingError(Exception):
    """Embedding failed, and the message says why in words a human can act on.

    One exception type for every underlying cause (timeout, refused connection,
    rate limit, rejected key) because the CALLER's decision is the same for all
    of them: mark the candidate `failed`, store this message in
    `ingest_error`, and offer a retry. The specific cause belongs in the
    message, not in the type.
    """


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn texts into vectors.

    Java comparison: an interface - but a STRUCTURAL one. A class is an
    `Embedder` because it has a matching `embed`, not because it declared
    `implements Embedder`. Nothing below needs to import this to satisfy it,
    which is exactly why a test can pass a three-line stub of its own.

    `runtime_checkable` only makes `isinstance` check that the method EXISTS -
    not its signature. It is here for a readable error at the boundary, never
    as a substitute for the type checker.
    """

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the SAME ORDER as the input.

        The order is the contract, and it is the whole contract. The caller
        zips these vectors back onto the chunks they came from, so a
        re-ordering does not raise - it silently files every chunk's text under
        another chunk's vector, and retrieval just quietly stops working.
        """
        ...


class FakeEmbedder:
    """Deterministic pseudo-vectors, for tests and for running with no key.

    The same text always gives the same vector, so a test can assert that two
    identical chunks embed identically and that search returns a stable order.
    The vectors carry no meaning: `FakeEmbedder` proves the PLUMBING works -
    that the right text reached the right row - and nothing about relevance.
    An eval run has to use the real thing.

    Normalised to unit length because the index is cosine distance, and a
    collection of wildly different magnitudes makes distances that are
    technically valid and impossible to reason about while debugging.
    """

    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # Recorded so a test can assert on BATCHING - that 100 chunks did not
        # become 100 requests - which is otherwise invisible from the outside.
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        # Seeded from a hash of the text, not from `hash()`: Python salts
        # `hash()` per process, so the "deterministic" vectors would change
        # between runs and any test comparing across processes would flap.
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        generator = random.Random(seed)
        values = [generator.gauss(0.0, 1.0) for _ in range(self.dimensions)]
        magnitude = sum(value * value for value in values) ** 0.5 or 1.0
        return [value / magnitude for value in values]


class OpenRouterEmbedder:
    """The real one: OpenAI-shaped `/embeddings` over httpx.

    Holds no client of its own. A client per call is a new TLS handshake per
    call, and a client created in `__init__` outlives the event loop it was
    built on, which in async code is a bug that only appears under a second
    test. The client is opened for the span of `embed` instead.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.openrouter_api_key
        self.base_url = base_url or settings.openrouter_base_url
        self.model = model or settings.embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        self.timeout = timeout if timeout is not None else settings.embedding_timeout_seconds
        if not self.api_key:
            # Checked here rather than on the first request, so the failure
            # names the missing setting instead of arriving as an HTTP 401.
            raise EmbeddingError(
                "No OpenRouter API key is configured; set OPENROUTER_API_KEY in .env."
            )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            # An empty request is a wasted round trip that some providers
            # reject outright. `needs_ocr` resumes reach this with no chunks.
            return []

        vectors: list[list[float]] = []
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout) as client:
            for batch in _batched(texts, self.batch_size):
                vectors.extend(await self._embed_batch(client, batch))
        return vectors

    async def _embed_batch(
        self, client: httpx.AsyncClient, batch: Sequence[str]
    ) -> list[list[float]]:
        last_error = "unknown error"
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = await client.post(
                    "/embeddings",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"model": self.model, "input": list(batch)},
                )
            except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as exc:
                # A timeout is the one failure where the request may well have
                # SUCCEEDED and only the answer was lost. Retrying it can mean
                # paying twice; that is accepted, because embeddings are cheap
                # and a half-ingested resume is not.
                last_error = f"{type(exc).__name__}: {exc}"
            except httpx.HTTPError as exc:
                # Every other transport failure, which a retry cannot fix.
                raise EmbeddingError(f"The embedding service could not be reached: {exc}") from exc
            else:
                if response.status_code == 200:
                    return _vectors_from(response.json(), expected=len(batch))
                if response.status_code not in RETRYABLE_STATUS:
                    raise EmbeddingError(
                        f"The embedding service rejected the request "
                        f"(HTTP {response.status_code}): {_brief(response.text)}"
                    )
                last_error = f"HTTP {response.status_code}: {_brief(response.text)}"

            if attempt + 1 < MAX_ATTEMPTS:
                # Exponential, so two retries do not arrive while the same rate
                # limit is still in force.
                await asyncio.sleep(BACKOFF_SECONDS * (2**attempt))

        raise EmbeddingError(
            f"The embedding service failed after {MAX_ATTEMPTS} attempts: {last_error}"
        )


def _batched(texts: Sequence[str], size: int) -> list[Sequence[str]]:
    """Split into request-sized groups.

    Not one request per chunk: a 30-resume corpus is some 250 chunks, which is
    250 HTTP round trips and 250 chances to hit the rate limit, for a job the
    API is happy to do in four.
    """
    return [texts[start : start + size] for start in range(0, len(texts), size)]


def _vectors_from(payload: object, *, expected: int) -> list[list[float]]:
    """Read the vectors out of a response, IN THE ORDER WE ASKED FOR THEM.

    The sort on `index` is the important line in this file. The API returns an
    object per input carrying its own `index`, and the array is not promised to
    be in that order - a batched or parallelised backend has every right to
    answer out of order. Trusting the array order does not raise; it attaches
    chunk 7's vector to chunk 3, and retrieval degrades silently with every row
    looking perfectly well-formed.

    The count is checked too, because a short response would otherwise zip
    cleanly against the first N chunks and leave the rest mis-filed.
    """
    if not isinstance(payload, dict):
        raise EmbeddingError("The embedding service returned an unexpected response.")
    items = payload.get("data")
    if not isinstance(items, list):
        raise EmbeddingError("The embedding response contained no data.")
    if len(items) != expected:
        raise EmbeddingError(
            f"The embedding service returned {len(items)} vectors for {expected} texts."
        )

    ordered = sorted(items, key=lambda item: item.get("index", 0))
    vectors = [item["embedding"] for item in ordered]
    for vector in vectors:
        if len(vector) != EMBEDDING_DIMENSIONS:
            # Caught here rather than on insert: Postgres would report a
            # dimension mismatch on a column, naming neither the model nor the
            # setting that actually caused it.
            raise EmbeddingError(
                f"The model returned {len(vector)}-dimensional vectors; "
                f"this database stores {EMBEDDING_DIMENSIONS}. "
                "Changing embedding model needs a migration."
            )
    return vectors


def _brief(body: str) -> str:
    """A provider error body, short enough to store in `ingest_error`."""
    return body.strip().replace("\n", " ")[:300]


def get_embedder() -> Embedder:
    """The embedder the app uses: real when a key is configured, fake when not.

    Falling back rather than failing keeps the pipeline runnable with no key -
    useful for the chunking and storage work, and honest about what it proves,
    because `FakeEmbedder`'s vectors mean nothing. The service takes its
    embedder as an ARGUMENT, so a test never depends on this choice.
    """
    if get_settings().openrouter_api_key:
        return OpenRouterEmbedder()
    return FakeEmbedder()
