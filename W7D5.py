import glob
import json
import os
from pypdf import PdfReader
import chromadb



BASELINE_CFG = {
    "tag": "BEFORE_BASELINE",
    "chunk_size": 500,
    "overlap": 80,
    "top_k": 4,
    "system_prompt": (
        "You answer strictly from the provided context. If the answer is missing, "
        'reply "Not found in the document." Include (Source: <file>, page <page>).'
    ),
}

EXPERIMENT_CFG = {
    "tag": "AFTER_EXPERIMENT",
    "chunk_size": 700,
    "overlap": 120,
    "top_k": 5,
    "system_prompt": (
        "You are a careful research assistant. Answer in clear Arabic using only the "
        "context passages provided.\n"
        '- If the fact is not explicitly stated in the context, respond with: "Not found in the document." '
        "Do not guess or add outside details.\n"
        "- When answering, end with: (Source: <file_name>, page <page_number>)."
    ),
}

ARABIC_QUESTIONS = [
    "ما هو الموضوع الرئيسي أو الهدف الأساسي من هذا المستند؟",
    "لخّص أبرز المفاهيم والأفكار الواردة في المستند.",
    "ما هي البنية أو المعمارية أو النظام المذكور في المستند؟",
    "كيف يتم تنظيم البيانات أو العناصر أو الكيانات؟",
    "ما هي أبرز التحديات أو القيود أو المفاضلات المذكورة؟",
    "ما هي الأساليب أو الخطوات أو آليات العمل الموضحة؟",
    "ما هي الأمثلة أو حالات الاستخدام المقدمة؟",
    "ما هي القواعد أو الضوابط أو أفضل الممارسات المذكورة؟",
    "كيف يتم التعامل مع الأداء أو الفهرسة أو الاستعلام؟",
    "ما هي الخلاصات أو التوصيات الختامية؟",
]


def locate_arabic_pdf(dirs: list[str] | None = None) -> str:
    for path in dirs or [".", "..", "../.."]:
        candidates = sorted(glob.glob(os.path.join(path, "*.pdf")))
        if candidates:
            return candidates[0]
    raise FileNotFoundError("No PDF file found in search paths.")


def load_pages(pdf_path: str) -> list[tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []
    for page_idx, page in enumerate(reader.pages, start=1):
        normalized = " ".join((page.extract_text() or "").split())
        if normalized:
            pages.append((page_idx, normalized))
    if not pages:
        raise ValueError("No text could be extracted from the PDF.")
    return pages


def make_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    pieces = []
    cursor = 0
    step = max(chunk_size - overlap, 1)
    while cursor < len(text):
        limit = min(cursor + chunk_size, len(text))
        block = text[cursor:limit].strip()
        if block:
            pieces.append(block)
        if limit >= len(text):
            break
        cursor += step
    return pieces


def ask_model(system_prompt: str, user_prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "[GEMINI_API_KEY missing - inspect retrieved chunks or set the API key]"
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
            ),
        )
        return (res.text or "").strip()
    except Exception as exc:
        return f"[Model error]: {exc}"


def evaluate_variant(
    pages: list[tuple[int, str]], file_name: str, cfg: dict
) -> list[dict]:
    ids, docs, metas = [], [], []
    counter = 0
    for page_num, content in pages:
        for chunk in make_chunks(content, cfg["chunk_size"], cfg["overlap"]):
            ids.append(f"{cfg['tag']}_{counter}")
            docs.append(chunk)
            metas.append({"source": file_name, "page": page_num, "chunk_id": counter})
            counter += 1

    client = chromadb.Client()
    col_name = f"ar_rag_ab_{cfg['tag'].lower()}"
    try:
        client.delete_collection(name=col_name)
    except Exception:
        pass
    collection = client.create_collection(name=col_name)
    collection.add(ids=ids, documents=docs, metadatas=metas)

    outputs = []
    for q_idx, question in enumerate(ARABIC_QUESTIONS, start=1):
        found = collection.query(query_texts=[question], n_results=cfg["top_k"])
        r_docs = found["documents"][0] if found.get("documents") and found["documents"][0] else []
        r_metas = found["metadatas"][0] if found.get("metadatas") and found["metadatas"][0] else []
        r_dists = found["distances"][0] if found.get("distances") and found["distances"][0] else []

        context_body = "\n\n".join(
            f"[Passage {i} | file: {m.get('source')} | page: {m.get('page')}]\n{d}"
            for i, (d, m) in enumerate(zip(r_docs, r_metas), start=1)
        )
        prompt = f"Context:\n{context_body}\n\nQuestion:\n{question}"
        reply = ask_model(cfg["system_prompt"], prompt)

        top_meta = r_metas[0] if r_metas else {}
        top_dist = r_dists[0] if r_dists else None
        outputs.append(
            {
                "q_num": q_idx,
                "question": question,
                "answer": reply,
                "top_source": top_meta.get("source"),
                "top_page": top_meta.get("page"),
                "top_distance": round(float(top_dist), 4) if isinstance(top_dist, (int, float)) else None,
            }
        )
    return outputs


def main():
    pdf_file = locate_arabic_pdf()
    file_name = os.path.basename(pdf_file)
    pages = load_pages(pdf_file)

    before_runs = evaluate_variant(pages, file_name, BASELINE_CFG)
    after_runs = evaluate_variant(pages, file_name, EXPERIMENT_CFG)

    paired_results = []
    for b_item, a_item in zip(before_runs, after_runs):
        paired_results.append(
            {
                "q_num": b_item["q_num"],
                "question": b_item["question"],
                "before": b_item,
                "after": a_item,
            }
        )
        print(f"Q{b_item['q_num']:02d}: {b_item['question']}")
        print(f"  [BEFORE] {b_item['answer']} | (p.{b_item['top_page']}, dist={b_item['top_distance']})")
        print(f"  [AFTER]  {a_item['answer']} | (p.{a_item['top_page']}, dist={a_item['top_distance']})")
        print("-" * 70)

    report_name = "arabic_ab_comparison.json"
    with open(report_name, "w", encoding="utf-8") as out:
        json.dump(
            {
                "source": file_name,
                "before_config": BASELINE_CFG,
                "after_config": EXPERIMENT_CFG,
                "comparison": paired_results,
            },
            out,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nSaved comparison to {report_name}")


if __name__ == "__main__":
    main()
