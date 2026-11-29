import chromadb
from pypdf import PdfReader

pdf_file_path = "Database Assignment 2.pdf"
pdf_reader = PdfReader(pdf_file_path)

extracted_pages = []
for page_num, page in enumerate(pdf_reader.pages, start=1):
    raw_text = page.extract_text() or ""
    normalized_text = " ".join(raw_text.split())
    if normalized_text:
        extracted_pages.append({
            "page": page_num,
            "source": pdf_file_path,
            "text": normalized_text
        })


def chunk_text_overlap(text, chunk_size, overlap):
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")
    result_chunks = []
    pos = 0
    step = chunk_size - overlap
    while pos < len(text):
        end_pos = pos + chunk_size
        piece = text[pos:end_pos].strip()
        if piece:
            result_chunks.append(piece)
        pos += step
    return result_chunks


chunk_configs = {
    "small": {"chunk_size": 140, "overlap": 30},
    "medium": {"chunk_size": 500, "overlap": 100},
    "large": {"chunk_size": 1500, "overlap": 250}
}

chroma_client = chromadb.PersistentClient(path="./chroma_chunking_db")

for cfg_name, cfg_params in chunk_configs.items():
    col_name = f"db_assign_chunks_{cfg_name}"
    existing_cols = [col.name for col in chroma_client.list_collections()]
    if col_name in existing_cols:
        chroma_client.delete_collection(name=col_name)

    collection = chroma_client.get_or_create_collection(name=col_name)

    docs_list = []
    ids_list = []
    metas_list = []

    chunk_counter = 1
    for page_item in extracted_pages:
        pieces = chunk_text_overlap(
            page_item["text"],
            cfg_params["chunk_size"],
            cfg_params["overlap"]
        )
        for idx, chunk_str in enumerate(pieces, start=1):
            docs_list.append(chunk_str)
            ids_list.append(f"{cfg_name}_p{page_item['page']}_c{idx}_{chunk_counter}")
            metas_list.append({
                "source": page_item["source"],
                "page": page_item["page"],
                "config": cfg_name
            })
            chunk_counter += 1

    if docs_list:
        collection.add(
            documents=docs_list,
            ids=ids_list,
            metadatas=metas_list
        )
    print(f"Configuration '{cfg_name}': stored {len(docs_list)} chunks.")

test_questions = [
    "What is the Primary Key in the given unnormalized table?",
    "Why does the table satisfy 1NF?",
    "Why is partial dependency impossible in this table when checking 2NF?",
    "What are the three database anomalies mentioned when storing JobTitle directly?",
    "Which attribute acts as a Foreign Key in the Employees table after redesigning for 3NF?",
    "How does JobID relate to JobTitle in the original table, and how is that relationship separated in the 3NF redesign?",
    "Which employees have JobID J01, what are their salaries, and how are they represented in the normalized 3NF tables?",
    "How does moving from the original table to the 3NF schema solve data repetition and update problems?",
    "How do you write a SQL query using a LEFT JOIN and window functions to rank employees by salary per department?",
    "What are the best practices for configuring Kubernetes autoscaling policies for a high-traffic microservice?"
]

for cfg_name in chunk_configs:
    collection = chroma_client.get_collection(name=f"db_assign_chunks_{cfg_name}")
    print(f"\n=== Results for '{cfg_name}' ===")
    for q_idx, question in enumerate(test_questions, start=1):
        res = collection.query(
            query_texts=[question],
            n_results=3
        )
        print(f"\nQ{q_idx}: {question}")
        returned_docs = res["documents"][0]
        returned_metas = res["metadatas"][0]
        for rank, (doc, meta) in enumerate(zip(returned_docs, returned_metas), start=1):
            print(f"  Rank {rank} | Source: {meta['source']} | Page: {meta['page']}")
            print(f"  Text: {doc[:120]}...")
