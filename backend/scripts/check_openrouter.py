"""Day 1 decision: does your OpenRouter key do chat AND embeddings?

Run from backend/:  uv run python -m scripts.check_openrouter

Module path, not file path: running from backend/ makes `app` and `scripts`
top-level packages, so `python -m` resolves the imports the same way the server
does. Running `python scripts/check_openrouter.py` would break `import app`.
"""

import asyncio
import json
import sys

import httpx

from app.config import get_settings

CHAT_MODELS = [
    "openai/gpt-4o-mini",
    "google/gemma-4-26b-a4b-it:free",
]

EMBEDDING_MODELS = [
    "openai/text-embedding-3-small",
    "text-embedding-3-small",
]


def _headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


async def check_chat(client: httpx.AsyncClient, key: str, model: str) -> None:
    print(f"\n[chat] {model}")
    try:
        response = await client.post(
            "/chat/completions",
            headers=_headers(key),
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Reply with the single word: pong"}],
                "max_tokens": 10,
            },
        )
    except httpx.HTTPError as exc:
        print(f"  NETWORK ERROR {type(exc).__name__}: {exc}")
        return

    print(f"  HTTP {response.status_code}")
    if response.status_code != 200:
        # These three mean very different things, so say which it is:
        #   404 - the model is gone, change the name
        #   429 - the name is FINE, the shared pool is saturated. Common on
        #         ":free" variants; do not put one on a demo path
        #   401/403 - key problem
        meaning = {
            404: "model does not exist / retired -> pick another name",
            429: "model EXISTS but is rate-limited upstream (typical of :free) -> unreliable",
            401: "key rejected",
            403: "key lacks access to this model",
        }.get(response.status_code, "unexpected")
        print(f"  -> {meaning}")
        print(f"  body: {response.text[:300]}")
        return
    data = response.json()
    content = data["choices"][0]["message"]["content"]
    print(f"  OK reply: {content.strip()!r}")


async def check_embedding(client: httpx.AsyncClient, key: str, model: str) -> bool:
    print(f"\n[embeddings] {model}")
    try:
        response = await client.post(
            "/embeddings",
            headers=_headers(key),
            json={"model": model, "input": "RolePilot embedding smoke test"},
        )
    except httpx.HTTPError as exc:
        print(f"  NETWORK ERROR {type(exc).__name__}: {exc}")
        return False

    print(f"  HTTP {response.status_code}")
    if response.status_code != 200:
        print(f"  body: {response.text[:400]}")
        return False
    data = response.json()
    vector = data["data"][0]["embedding"]
    print(f"  OK dimensions: {len(vector)}")
    print(f"  first 5 values: {[round(v, 5) for v in vector[:5]]}")
    return True


async def main() -> int:
    settings = get_settings()
    key = settings.openrouter_api_key
    if not key:
        print("OPENROUTER_API_KEY is empty. Put your key in .env, then rerun.")
        return 1

    # Never print the key itself.
    print(f"base_url : {settings.openrouter_base_url}")
    print(f"key      : {key[:8]}... ({len(key)} chars)")

    async with httpx.AsyncClient(
        base_url=settings.openrouter_base_url, timeout=60.0
    ) as client:
        try:
            whoami = await client.get("/key", headers=_headers(key))
            print(f"\n[auth] GET /key -> HTTP {whoami.status_code}")
            if whoami.status_code == 200:
                print(f"  {json.dumps(whoami.json(), indent=2)[:600]}")
            else:
                print(f"  body: {whoami.text[:400]}")
        except httpx.HTTPError as exc:
            print(f"\n[auth] NETWORK ERROR {type(exc).__name__}: {exc}")

        for model in CHAT_MODELS:
            await check_chat(client, key, model)

        any_embeddings = False
        for model in EMBEDDING_MODELS:
            if await check_embedding(client, key, model):
                any_embeddings = True

    print("\n" + "=" * 60)
    if any_embeddings:
        print("VERDICT: embeddings work on OpenRouter. Use them in step 3.")
    else:
        print(
            "VERDICT: no embedding model answered.\n"
            "OpenRouter is chat-first and often does NOT proxy /embeddings.\n"
            "Fallback: a local sentence-transformers model, or an OpenAI key\n"
            "used directly for embeddings only. Send this output over."
        )
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
