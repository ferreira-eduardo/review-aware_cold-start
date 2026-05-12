import nltk
import spacy
import warnings
import argparse
import pandas as pd
from pathlib import Path
import os, sys, json, time, logging
from contextlib import contextmanager
from nltk.tokenize import sent_tokenize
from pyabsa import AspectTermExtraction as ATEPC
from sklearn.preprocessing import MinMaxScaler

nltk.download('punkt_tab')
nltk.download("punkt")
nlp = spacy.load("en_core_web_sm")


warnings.filterwarnings("ignore", category=DeprecationWarning, module="importlib")


def safe_chunks(text, max_words=400):
    if len(text.split()) <= max_words:
        return [text]

    sentences = sent_tokenize(text)
    chunks, current, current_len = [], [], 0

    for sent in sentences:
        w = len(sent.split())

        if current_len + w > max_words and current:
            chunks.append(" ".join(current))
            current, current_len = [], 0

        if w > max_words:
            parts = [p.strip() for p in sent.split(",") if len(p.strip()) > 8]
            chunks.extend(parts)
        else:
            current.append(sent)
            current_len += w

    if current:
        chunks.append(" ".join(current))

    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument('--dataset_name', type=str, default=None)
    parser.add_argument('--is_sample', type=bool, default=True)

    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    logging.getLogger("pyabsa").setLevel(logging.CRITICAL)

    aspect_extractor = ATEPC.AspectExtractor(
        "english",
        auto_device=True
    )

    if args.is_sample:
        df = pd.read_csv(args.dataset_path).sample(n=5_000, random_state=42)
    else:
        df = pd.read_csv(args.dataset_path)

    scaler = MinMaxScaler()
    df['rating_normalized'] = scaler.fit_transform(df[['rating']])

    @contextmanager
    def suppress_stdout():
        with open(os.devnull, "w") as devnull:
            old = sys.stdout
            sys.stdout = devnull
            try:
                yield
            finally:
                sys.stdout = old

    # ── 1. Pre-build ALL chunks upfront (CPU work, done once) ────────────────────
    print("Pre-building chunks...")

    all_chunks = []  # flat list of text strings
    all_meta = []  # parallel list of metadata dicts

    for idx, row in df.iterrows():
        for chunk in safe_chunks(row["review"]):
            all_chunks.append(chunk)
            all_meta.append({
                "review_id": idx,
                "rating_normalized": row["rating_normalized"]
            })


    # ── 2. Feed GPU in large batches with no Python overhead in the loop ─────────
    BATCH_SIZE = 256  # L40S has 48GB — use it
    CHECKPOINT_PATH = Path(f"{args.dataset_name}_aspects_checkpoint_sample.jsonl")

    processed_ids = set()
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH) as f:
            for line in f:
                processed_ids.add(json.loads(line)["review_id"])
        print(f"Resuming — {len(processed_ids):,} reviews already done")

    # Filter chunks belonging to already-processed reviews
    if processed_ids:
        pairs = [(c, m) for c, m in zip(all_chunks, all_meta)
                 if m["review_id"] not in processed_ids]
        all_chunks = [p[0] for p in pairs]
        all_meta = [p[1] for p in pairs]

    print(f"Chunks to process: {len(all_chunks):,}")

    # ── 3. Main loop — pure GPU feeding, minimal CPU work ───────────────────────
    t_start = time.time()
    n_done = 0

    with open(CHECKPOINT_PATH, "a") as f_out:
        for batch_start in range(0, len(all_chunks), BATCH_SIZE):
            batch_texts = all_chunks[batch_start: batch_start + BATCH_SIZE]
            batch_meta = all_meta[batch_start: batch_start + BATCH_SIZE]

            with suppress_stdout():
                results = aspect_extractor.predict(
                    batch_texts,
                    pred_sentiment=True,
                    ignore_error=True
                )

            for res, meta in zip(results, batch_meta):
                record = {
                    "review_id": meta["review_id"],
                    "aspect": res.get("aspect", []),
                    "sentiment": res.get("sentiment", []),
                    "confidence": res.get("confidence", []),
                    "rating_normalized": meta["rating_normalized"],
                }
                f_out.write(json.dumps(record) + "\n")

            n_done += len(batch_texts)

            # Progress every 10 batches
            if (batch_start // BATCH_SIZE) % 10 == 0:
                elapsed = time.time() - t_start
                rate = n_done / elapsed
                remaining = (len(all_chunks) - n_done) / rate if rate > 0 else 0
                print(f"\r  {n_done:,}/{len(all_chunks):,} chunks"
                      f"  {rate:.0f} chunks/s"
                      f"  ETA {remaining / 60:.1f} min", end="", flush=True)


if __name__ == "__main__":
    main()


