"""
Neurivion Technologies — RAG-Powered Company Knowledge Base
Grounds AI decisions in exact company pricing sheets, SOPs, and local regulations.
"""

import os
from typing import List
import chromadb
from chromadb.utils import embedding_functions

DATA_PATH = os.path.join(os.path.dirname(__file__), "../../data/sops_and_pricing/pricing_and_sops.md")
DB_DIR = os.path.join(os.path.dirname(__file__), "../../data/chroma_store")


class CompanyKnowledgeRAG:
    def __init__(self):
        os.makedirs(DB_DIR, exist_ok=True)
        self.client = chromadb.PersistentClient(path=DB_DIR)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        )
        self.collection = self.client.get_or_create_collection(
            name="neurivion_field_sops",
            embedding_function=self.embed_fn,
        )
        if self.collection.count() == 0 and os.path.exists(DATA_PATH):
            self.ingest_markdown(DATA_PATH)

    def ingest_markdown(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = [c.strip() for c in text.split("## ") if c.strip()]
        ids = [f"sop_chunk_{i}" for i in range(len(chunks))]
        docs = [f"## {c}" for c in chunks]
        self.collection.upsert(ids=ids, documents=docs)
        print(f"[RAG] Indexed {len(docs)} SOP & pricing sections into ChromaDB.")

    def retrieve_rules(self, query: str, top_k: int = 2) -> str:
        results = self.collection.query(query_texts=[query], n_results=top_k)
        docs = results.get("documents", [[]])[0]
        return "\n\n---\n\n".join(docs)


if __name__ == "__main__":
    rag = CompanyKnowledgeRAG()
    print(rag.retrieve_rules("fallen oak tree 20 inch diameter near power lines"))
