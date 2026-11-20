#!/usr/bin/env python3
"""Generate embeddings for all embeddable messages that don't have them yet.

Batches requests to OpenAI API. Tracks progress. Safe to interrupt and resume.
"""

import logging
import os
import sys
import time

import psycopg2
from openai import OpenAI

from .embed import (
    should_embed,
    content_hash,
    find_embeddable_messages,
    store_embedding,
    store_embeddings_batch,
    get_embedding_stats,
    compute_hashes_for_messages,
)
from .db import get_connection, DB_CONFIG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

KEY_FILE = "~/corpus/isaac-workspace-corpus/etc/api-keys/openai.key"


def get_api_key() -> str:
    """Resolve the OpenAI key LAZILY.

    This used to be a module-level default argument, so importing this module opened and
    read the key file at import time. A missing or unreadable file therefore raised during
    import — before any logging was configured — which under a scheduled run means the job
    dies with a bare traceback to a log nobody reads, and no alarm. Worse, it broke
    importers that only wanted a helper and never intended to call the API at all.
    """
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()
    path = os.path.expanduser(KEY_FILE)
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError as exc:
        raise RuntimeError(
            f"No OpenAI key: OPENAI_API_KEY unset and {path} unreadable ({exc})"
        ) from exc


MODEL = "text-embedding-3-large"
BATCH_SIZE = 100  # OpenAI supports up to 2048 inputs per request
MAX_TOKENS_PER_BATCH = 500_000  # stay well under rate limits
MAX_CONSECUTIVE_FAILURES = 3  # then abort: a dead key/balance fails every batch identically


def generate_embeddings_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Call OpenAI embeddings API for a batch of texts."""
    response = client.embeddings.create(
        model=MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def main():
    conn = get_connection()
    client = OpenAI(api_key=get_api_key())

    # Step 1: Compute content hashes for any messages missing them
    logger.info("Computing content hashes...")
    compute_hashes_for_messages(conn)

    # Step 2: Find messages that need embedding
    logger.info("Finding embeddable messages...")
    candidates = find_embeddable_messages(conn)

    if not candidates:
        stats = get_embedding_stats(conn)
        logger.info(f"Nothing to embed. Stats: {stats}")
        conn.close()
        return

    logger.info(f"{len(candidates)} messages to embed")

    # Step 3: Batch embed
    total_embedded = 0
    total_tokens = 0
    start_time = time.time()
    # FAIL FAST (2026-11-20, arch-defect-sweep N025). A dead key or an empty OpenAI balance (429
    # insufficient_quota) failed EVERY batch, and the loop logged-and-continued through all ~180k
    # candidates: ~42 min per pass, "Done: 0 embedded", exit 0 -- 90 passes in a row that no
    # watchdog could tell from success. Now: MAX_CONSECUTIVE_FAILURES failed batches in a row
    # abort the run, and a run that had candidates but embedded nothing exits non-zero.
    consecutive_failures = 0
    last_error = ""

    for i in range(0, len(candidates), BATCH_SIZE):
        batch = candidates[i:i + BATCH_SIZE]
        texts = [c["content"] for c in batch]
        hashes = [c["content_hash"] for c in batch]

        try:
            embeddings = generate_embeddings_batch(client, texts)

            # ONE commit per API batch, not one per row (was 57k fsyncs on a backfill).
            total_embedded += store_embeddings_batch(
                conn, list(zip(hashes, (t[:200] for t in texts), embeddings))
            )

            # Rough token estimate (4 chars per token)
            batch_chars = sum(len(t) for t in texts)
            batch_tokens = batch_chars // 4
            total_tokens += batch_tokens

            elapsed = time.time() - start_time
            rate = total_embedded / elapsed if elapsed > 0 else 0
            cost_estimate = total_tokens / 1_000_000 * 0.13

            logger.info(
                f"Batch {i // BATCH_SIZE + 1}: "
                f"{total_embedded}/{len(candidates)} embedded "
                f"(~{total_tokens:,} tokens, ~${cost_estimate:.3f}, "
                f"{rate:.0f}/sec)"
            )

            consecutive_failures = 0

        except Exception as e:
            logger.error(f"Batch failed at offset {i}: {e}")
            consecutive_failures += 1
            last_error = str(e)
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                logger.error(
                    f"ABORT: {consecutive_failures} consecutive batch failures; "
                    f"{total_embedded} embedded this run; last error: {last_error[:300]}"
                )
                break
            # Continue with next batch — already-stored embeddings are safe
            continue

    elapsed = time.time() - start_time
    cost_estimate = total_tokens / 1_000_000 * 0.13

    logger.info(
        f"Done: {total_embedded} embedded in {elapsed:.1f}s, "
        f"~{total_tokens:,} tokens, ~${cost_estimate:.3f}"
    )

    stats = get_embedding_stats(conn)
    logger.info(f"Final stats: {stats}")
    conn.close()

    if total_embedded == 0:
        # Candidates existed (the empty case returned above) and none landed: this run FAILED.
        logger.error(f"FAILED: 0 of {len(candidates)} embedded; last error: {last_error[:300]}")
        sys.exit(2)


if __name__ == "__main__":
    main()
