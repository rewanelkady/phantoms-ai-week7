import glob
import json
import os
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

RUN_MODE = "NORMAL"

DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 80
DEFAULT_TOP_K = 4

GROUNDED_PROMPT = """You are a careful research assistant. Answer strictly using the provided context chunks.
Rules:
1. Rely only on facts explicitly stated in the numbered context blocks below.
2. Do not bring in outside knowledge, guess, or extrapolate beyond the context.
3. If the answer is not clearly present in the context, reply with: "Not found in the document."
4. When answering, cite the source at the end like this: (Source: <file_name>, page <page_number>).
"""

OPEN_PROMPT = """You are a helpful assistant. Answer the user's question clearly and draw on general knowledge if needed."""

TEST_QUESTIONS = [
    "What is the main topic or objective of this document?",
    "Summarize the key concepts discussed in the document.",
    "What database or storage architecture is mentioned?",
    "How are data models, tables, or entities structured?",
    "What are the main challenges, limitations, or trade-offs?",
    "What methods, algorithms, or workflows are described?",
    "What examples or use cases are provided?",
    "What rules, constraints, or best practices are highlighted?",
    "How is performance, indexing, or querying handled?",
    "What conclusions or recommendations are given?",
]


def locate_pdf(search_paths: list[str] | None = None) -> str:
    for folder in search_paths or [".", "..", "../.."]:
        matches = sorted(glob.glob(os.path.join(folder, "*.pdf")))
        if matches:
            return matches[0]
    raise FileNotFoundError("No PDF file found in the target directories.")


def read_pdf_pages(pdf_path: str) -> list[tuple[int, str]]:
    reader = PdfReader(pdf_path)
    extracted = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            extracted.append((page_num, text))
    if not extracted:
        raise ValueError("PDF has no extractable text.")
    return extracted


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    pos = 0
    stride = max(chunk_size - overlap, 1)
    while pos < len(text):
        end = min(pos + chunk_size, len(text))
        segment = text[pos:end].strip()
        if segment:
            chunks.append(segment)
        if end >= len(text):
            break
        pos += stride
    return chunks


def resolve_config(mode: str) -> dict:
    cfg = {
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "overlap": DEFAULT_OVERLAP,
        "top_k": DEFAULT_TOP_K,
        "system_prompt": GROUNDED_PROMPT,
        "corrupt_metadata": False,
        "corrupt_query_embedding": False,
    }

    if mode == "BREAK_CHUNK_SMALL":
        cfg["chunk_size"] = 60
        cfg["overlap"] = 10
    elif mode == "BREAK_CHUNK_LARGE":
        cfg["chunk_size"] = 4000
        cfg["overlap"] = 200
    elif mode == "BREAK_TOPK_1":
        cfg["top_k"] = 1
    elif mode == "BREAK_TOPK_LARGE":
        cfg["top_k"] = 20
    elif mode == "BREAK_PROMPT":
        cfg["system_prompt"] = OPEN_PROMPT
    elif mode == "BREAK_METADATA":
        cfg["corrupt_metadata"] = True
    elif mode == "BREAK_EMBEDDING_QUERY":
        cfg["corrupt_query_embedding"] = True

    return cfg


def create_vector_store(pdf_path: str, chunk_size: int, overlap: int, corrupt_metadata: bool):
    doc_name = os.path.basename(pdf_path)
    pages = read_pdf_pages(pdf_path)

    ids, docs, metas = [], [], []
    chunk_idx = 0
    for page_num, page_text in pages:
        for piece in split_into_chunks(page_text, chunk_size=chunk_size, overlap=overlap):
            ids.append(f"chunk_{chunk_idx}")
            docs.append(piece)
            if corrupt_metadata:
                metas.append({"source": "UNKNOWN_FILE.pdf", "page": -1, "chunk_id": chunk_idx})
            else:
                metas.append({"source": doc_name, "page": page_num, "chunk_id": chunk_idx})
            chunk_idx += 1

    db = chromadb.Client()
    collection_name = f"rag_fault_lab_{RUN_MODE.lower()}"
    try:
        db.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = db.create_collection(name=collection_name)
    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, doc_name, len(docs)


def generate_answer(system_prompt: str, user_prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "[GEMINI_API_KEY not set - inspect retrieved chunks above to debug retrieval/indexing]"

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
            ),
        )
        return (response.text or "").strip()
    except Exception as err:
        return f"[LLM call failed]: {err}"


def run_experiment():
    cfg = resolve_config(RUN_MODE)
    pdf_path = locate_pdf()
    collection, doc_name, total_chunks = create_vector_store(
        pdf_path=pdf_path,
        chunk_size=cfg["chunk_size"],
        overlap=cfg["overlap"],
        corrupt_metadata=cfg["corrupt_metadata"],
    )

    fallback_embedder = embedding_functions.DefaultEmbeddingFunction()

    print(
        f"Mode: {RUN_MODE} | File: {doc_name} | "
        f"Chunks: {total_chunks} | top_k: {cfg['top_k']}\n"
    )

    records = []
    for idx, question in enumerate(TEST_QUESTIONS, start=1):
        if cfg["corrupt_query_embedding"]:
            perturbed_emb = fallback_embedder([f"NOISE_PREFIX :: {question[::-1]}"])
            query_res = collection.query(query_embeddings=perturbed_emb, n_results=cfg["top_k"])
        else:
            query_res = collection.query(query_texts=[question], n_results=cfg["top_k"])

        docs = query_res["documents"][0] if query_res.get("documents") and query_res["documents"][0] else []
        metas = query_res["metadatas"][0] if query_res.get("metadatas") and query_res["metadatas"][0] else []
        dists = query_res["distances"][0] if query_res.get("distances") and query_res["distances"][0] else []

        formatted_chunks = [
            f"[Chunk {i} | source: {m.get('source')} | page: {m.get('page')}]\n{d}"
            for i, (d, m) in enumerate(zip(docs, metas), start=1)
        ]
        context_str = "\n\n".join(formatted_chunks)

        prompt = f"Context:\n{context_str}\n\nQuestion:\n{question}"
        answer = generate_answer(cfg["system_prompt"], prompt)

        top_meta = metas[0] if metas else {}
        top_dist = dists[0] if dists else None
        snippet = (docs[0][:120] + "...") if docs else "No chunks retrieved"

        print(f"Q{idx:02d}: {question}")
        print(
            f"  - Top chunk: [page={top_meta.get('page')} | "
            f"source={top_meta.get('source')} | dist={top_dist}] -> {snippet}"
        )
        print(f"  - Answer: {answer}")
        print("-" * 70)

        records.append(
            {
                "q_num": idx,
                "question": question,
                "top_meta": top_meta,
                "top_distance": top_dist,
                "retrieved_count": len(docs),
                "answer": answer,
            }
        )

    report_path = f"fault_report_{RUN_MODE.lower()}.json"
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump({"mode": RUN_MODE, "config": cfg, "results": records}, fp, ensure_ascii=False, indent=2)

    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    run_experiment()
