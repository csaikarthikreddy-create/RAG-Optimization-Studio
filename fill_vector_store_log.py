#!/usr/bin/env python3
"""
Build vector stores (word / sentence / policy-question index), run queries,
and fill rag_hw02_submission_template - vector_store_log.csv.
"""
from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb
import fitz
import nltk
import numpy as np
import pandas as pd
from nltk.tokenize import sent_tokenize
from pymilvus import model

BASE = os.path.dirname(os.path.abspath(__file__))
CSV_TEMPLATE = os.path.join(BASE, "rag_hw02_submission_template - vector_store_log.csv")
QUESTIONS_XLSX = os.path.join(BASE, "CMU_Handbook_1000_Questions.xlsx")
PDF = os.path.join(BASE, "CMU Student Handbook 2023-24.pdf")
CHROMA_DIR = os.path.join(BASE, "chroma_fill_log")

# Part B: same as notebook selection
PART_B_QUERY = "Where are pets or animals allowed on CMU's campus?"

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def word_chunker(text, chunk_size=50, overlap=10):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += max(1, chunk_size - overlap)
    return chunks


def sentence_chunker(text, sentences_per_chunk=4, overlap_sents=1):
    sents = sent_tokenize(text)
    if not sents:
        return [text.strip()] if text and text.strip() else []
    chunks = []
    i = 0
    step = max(1, sentences_per_chunk - overlap_sents)
    while i < len(sents):
        block = sents[i : i + sentences_per_chunk]
        chunks.append(" ".join(block))
        i += step
    return chunks


def build_chunk_lists(doc, chunk_fn, **kwargs):
    text_chunks, doc_idxs = [], []
    for doc_idx, page in enumerate(doc):
        page_text = page.get_text("text")
        cur = chunk_fn(page_text, **kwargs)
        text_chunks.extend(cur)
        doc_idxs.extend([doc_idx] * len(cur))
    return text_chunks, doc_idxs


def encode_to_chroma_list(raw):
    """Match notebook: pymilvus ST returns list[np.ndarray]."""
    if isinstance(raw, np.ndarray):
        if raw.ndim == 1:
            return [raw.astype(float).tolist()]
        return raw.astype(float).tolist()
    out = []
    for v in raw:
        out.append(np.asarray(v, dtype=float).tolist())
    return out


def fresh_collection(client, name: str, metric: str = "cosine"):
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return client.create_collection(name=name, metadata={"hnsw:space": metric})


def add_to_chroma(coll, docs: list[str], emb_raw):
    vectors = encode_to_chroma_list(emb_raw)
    coll.add(
        ids=[str(i) for i in range(len(docs))],
        documents=docs,
        embeddings=vectors,
    )


def query_chroma_dense(coll, embedder, query: str, k: int) -> tuple[list[str], list[dict | None]]:
    q_raw = embedder.encode_documents([query])
    q_emb = encode_to_chroma_list(q_raw)
    res = coll.query(
        query_embeddings=q_emb,
        n_results=k,
        include=["documents", "metadatas"],
    )
    docs0 = (res.get("documents") or [[]])[0]
    metas0 = (res.get("metadatas") or [[]])[0]
    metas0 = [m if isinstance(m, dict) else None for m in (metas0 or [])]
    return docs0, metas0


def response_text_for_row(docs, metas, ridx: int, policy_index: bool) -> str:
    if ridx >= len(docs):
        return ""
    if policy_index and metas[ridx] and metas[ridx].get("handbook_chunk"):
        return str(metas[ridx]["handbook_chunk"])
    return str(docs[ridx]) if docs[ridx] else ""


def main():
    if not os.path.isfile(PDF):
        raise FileNotFoundError(PDF)
    if not os.path.isfile(CSV_TEMPLATE):
        raise FileNotFoundError(CSV_TEMPLATE)

    print("Loading PDF…")
    doc = fitz.open(PDF)

    print("Embedder…")
    embedder = model.dense.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2",
        device="cpu",
    )

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # --- Word-chunk index (Part A / B.I) ---
    print("Word chunks + embeddings…")
    tw, iw = build_chunk_lists(doc, word_chunker, chunk_size=50, overlap=10)
    emb_w = embedder.encode_documents(tw)
    coll_w = fresh_collection(client, "fill_word")
    add_to_chroma(coll_w, tw, emb_w)

    # --- Sentence-chunk index (Part B.II / B.III attachment source) ---
    print("Sentence chunks + embeddings…")
    ts, iss = build_chunk_lists(
        doc,
        sentence_chunker,
        sentences_per_chunk=4,
        overlap_sents=1,
    )
    emb_s = embedder.encode_documents(ts)
    coll_s = fresh_collection(client, "fill_sentence")
    add_to_chroma(coll_s, ts, emb_s)

    # --- Policy question index (Part B.III) ---
    if os.path.isfile(QUESTIONS_XLSX):
        print("Policy questions dataset…")
        pq = pd.read_excel(QUESTIONS_XLSX)
        qcol = "Question" if "Question" in pq.columns else pq.columns[2]
        pq_texts = pq[qcol].astype(str).tolist()
        print(f"  {len(pq_texts)} questions, batch embedding…")
        emb_p = embedder.encode_documents(pq_texts)
        pq_vectors = encode_to_chroma_list(emb_p)
        print("  matching each question to nearest sentence chunk…")
        res_map = coll_s.query(
            query_embeddings=pq_vectors,
            n_results=1,
            include=["documents"],
        )
        matched_chunks = [res_map["documents"][i][0] for i in range(len(pq_texts))]
        metadatas = [{"handbook_chunk": (c or "")[:8000]} for c in matched_chunks]
        coll_p = fresh_collection(client, "fill_policy")
        coll_p.add(
            ids=[str(i) for i in range(len(pq_texts))],
            documents=pq_texts,
            embeddings=pq_vectors,
            metadatas=metadatas,
        )
    else:
        print("WARNING: no CMU_Handbook_1000_Questions.xlsx — policy index skipped.")
        coll_p = None

    # --- Load template ---
    df = pd.read_csv(CSV_TEMPLATE)
    orig_cols = list(df.columns)
    df.columns = [c.strip() for c in df.columns]

    b_block = 0  # 0=word, 1=sentence, 2=policy

    print("Filling CSV rows…")
    for i in df.index:
        sec_raw = df.at[i, "Section"]
        if pd.isna(sec_raw):
            sec = ""
        else:
            sec = str(sec_raw).strip()

        if sec.startswith("After") or ("repeat the experiment" in sec.lower()):
            if "chunking" in sec.lower():
                b_block = 1
            elif "embedding" in sec.lower():
                b_block = 2
            continue

        if sec not in ("A", "B"):
            continue

        qt = df.at[i, "Query Text"]
        qtext = str(qt).strip() if pd.notna(qt) else ""
        if sec == "B":
            qtext = PART_B_QUERY
            df.at[i, "Query Text"] = PART_B_QUERY
        elif not qtext or qtext.startswith("["):
            continue

        k = int(float(df.at[i, "k parameter"]))
        rnum = int(float(df.at[i, "Response #"])) - 1

        if sec == "A":
            coll = coll_w
            policy_idx = False
        else:
            if b_block == 0:
                coll = coll_w
                policy_idx = False
            elif b_block == 1:
                coll = coll_s
                policy_idx = False
            else:
                coll = coll_p
                policy_idx = True

        if coll is None:
            df.at[i, "Response Text"] = ""
            continue

        docs, metas = query_chroma_dense(coll, embedder, qtext, k)
        df.at[i, "Response Text"] = response_text_for_row(
            docs, metas, rnum, policy_idx
        )

    df.columns = orig_cols
    out_path = CSV_TEMPLATE
    df.to_csv(out_path, index=False)
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
