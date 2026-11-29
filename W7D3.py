import glob
import json
import os
import chromadb
from pypdf import PdfReader

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 4

SYSTEM_PROMPT = """"You are a precise technical assistant who relies exclusively on the attached excerpts (Context) extracted from the document.  
Strictly adhere to the following rules:  
1. Answer only from the information clearly present in the Context.  
2. It is strictly forbidden to use external information, guess, or deduce anything not written in the Context.  
3. If the answer is not present in the Context, write exactly: 'Not available in the document.'  
4. When the answer is present, mention the source at the end of the answer in the format: (Source: <file name>, page <page number>)."
"""

EVAL_QUESTIONS = [
    "What is the Primary Key in the given unnormalized table?",
    "Why does the table satisfy 1NF?",
    "Why is partial dependency impossible in this table when checking 2NF?",
    "What are the three database anomalies mentioned when storing JobTitle directly?",
    "Which attribute acts as a Foreign Key in the Employees table after redesigning for 3NF?",
    "How does JobID relate to JobTitle in the original table, and how is that relationship separated in the 3NF redesign?",
    "Which employees have JobID J01, what are their salaries, and how are they represented in the normalized 3NF tables?",
    "How does moving from the original table to the 3NF schema solve data repetition and update problems?",
    "How do you write a SQL query using a LEFT JOIN and window functions to rank employees by salary per department?",
    "What are the best practices for configuring Kubernetes autoscaling policies for a high-traffic microservice?",
]


def locate_pdf_file(search_paths: list[str] | None = None) -> str:
    """Looking for a PDF file in the current folder or the parent folders."""
    if search_paths is None:
        search_paths = [".", "..", "../.."]

    for folder in search_paths:
        matched_pdfs = sorted(glob.glob(os.path.join(folder, "*.pdf")))
        if matched_pdfs:
            return matched_pdfs[0]

    raise FileNotFoundError(
      """ PDF file not found. Put the file in the project folder and then restart."""
    )


def read_pdf_pages(pdf_file: str) -> list[tuple[int, str]]:
    doc_reader = PdfReader(pdf_file)
    pages_list = []
    for p_num, page in enumerate(doc_reader.pages, start=1):
        clean_str = " ".join((page.extract_text() or "").split())
        if clean_str:
            pages_list.append((p_num, clean_str))

    if not pages_list:
        raise ValueError("The PDF file doesn’t contain any text that can be extracted.")
    return pages_list


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    pieces = []
    idx = 0
    step_size = max(chunk_size - overlap, 1)

    while idx < len(text):
        end_idx = min(idx + chunk_size, len(text))
        segment = text[idx:end_idx].strip()
        if segment:
            pieces.append(segment)
        if end_idx >= len(text):
            break
        idx += step_size

    return pieces


def prepare_vector_collection(pdf_file: str, chunk_size: int, overlap: int):
    file_name = os.path.basename(pdf_file)
    pages_list = read_pdf_pages(pdf_file)

    chunk_ids, chunk_docs, chunk_metas = [], [], []
    counter = 0

    for p_num, p_text in pages_list:
        for segment in split_into_chunks(p_text, chunk_size=chunk_size, overlap=overlap):
            chunk_ids.append(f"rag_chunk_{counter}")
            chunk_docs.append(segment)
            chunk_metas.append(
                {
                    "source": file_name,
                    "page": p_num,
                    "chunk_index": counter,
                }
            )
            counter += 1

    db_client = chromadb.PersistentClient(path="./chroma_chunking_db")
    col_name = "d3_rag_pipeline_col"
    try:
        db_client.delete_collection(name=col_name)
    except Exception:
        pass

    col = db_client.create_collection(name=col_name)
    col.add(ids=chunk_ids, documents=chunk_docs, metadatas=chunk_metas)
    return col, file_name, len(chunk_docs)


def build_context_block(docs: list[str], metas: list[dict]) -> str:
    blocks = []
    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        src = meta.get("source", "unknown.pdf")
        page = meta.get("page", "?")
        blocks.append(f"[مقطع {i} | المصدر: {src} | الصفحة: {page}]\n{doc}")
    return "\n\n".join(blocks)


def generate_llm_response(system_instruction: str, prompt_text: str, model_id: str = "gemini-2.5-flash") -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "[Warning: The environment variable GEMINI_API_KEY is not set correctly.]"

    try:
        from google import genai
        from google.genai import types

        genai_client = genai.Client(api_key=api_key)
        resp = genai_client.models.generate_content(
            model=model_id,
            contents=prompt_text,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
            ),
        )
        return (resp.text or "").strip()
    except Exception as err:
        return f"[خطأ في استدعاء Gemini API]: {err}"


def run_rag_query(question: str, col, top_k: int) -> dict:
    query_out = col.query(query_texts=[question], n_results=top_k)
    docs = query_out["documents"][0] if query_out.get("documents") and query_out["documents"][0] else []
    metas = query_out["metadatas"][0] if query_out.get("metadatas") and query_out["metadatas"][0] else []
    dists = query_out["distances"][0] if query_out.get("distances") and query_out["distances"][0] else []

    context_text = build_context_block(docs, metas)
    final_prompt = (
        f"Context:\n{context_text}\n\n"
        f"السؤال:\n{question}\n\n"
     
    )
    answer = generate_llm_response(SYSTEM_PROMPT, final_prompt)

    sources_info = [
        {
            "source": m.get("source"),
            "page": m.get("page"),
            "chunk_index": m.get("chunk_index"),
            "distance": round(float(d), 4),
        }
        for m, d in zip(metas, dists)
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources_info,
        "retrieved_chunks": docs,
    }


def run_direct_llm_query(question: str) -> str:
    return generate_llm_response(
        "Answer the question : ",
        question,
    )


def main():
    pdf_file = locate_pdf_file()
    col, file_name, total_chunks = prepare_vector_collection(
        pdf_file=pdf_file,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )

    print(f"File: {file_name} | Total: {total_chunks} | top_k={TOP_K}\n")

    rag_outputs = []
    for q_num, q_text in enumerate(EVAL_QUESTIONS, start=1):
        item = run_rag_query(q_text, col=col, top_k=TOP_K)
        rag_outputs.append(item)

        top_meta = item["sources"][0] if item["sources"] else {}
        print(f"Q{q_num:02d}: {q_text}")
        print(f"Result: {item['answer']}")
        print(
            f"{top_meta.get('source')} | Page {top_meta.get('page')} | "
            f"chunk #{top_meta.get('chunk_index')} | distance={top_meta.get('distance')}"
        )
        print("-" * 70)

  
    no_rag_outputs = []
    for q_text in EVAL_QUESTIONS[:3]:
        direct_ans = run_direct_llm_query(q_text)
        no_rag_outputs.append({"question": q_text, "no_rag_answer": direct_ans})
        print(f"Question: {q_text}")
        print(f"NOT RAG: {direct_ans}")
        print("-" * 70)

    report_payload = {
        "settings": {
            "source": file_name,
            "chunk_size": CHUNK_SIZE,
            "overlap": CHUNK_OVERLAP,
            "top_k": TOP_K,
            "total_chunks": total_chunks,
        },
        "rag_results": rag_outputs,
        "no_rag_results": no_rag_outputs,
    }

    with open("d3_rag_results.json", "w", encoding="utf-8") as out_file:
        json.dump(report_payload, out_file, ensure_ascii=False, indent=2)

    print("\n Done d3_rag_results.json")


if __name__ == "__main__":
    main()
