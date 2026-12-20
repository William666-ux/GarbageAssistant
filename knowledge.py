from pathlib import Path
from docx import Document
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


class Library:
    def __init__(self):
        doc = Document(next(Path("database").glob("垃圾分类知识库*.docx")))
        rows = {f"P{i}": p.text for i,p in enumerate(doc.paragraphs) if len(p.text)>12}
        for i, table in enumerate(doc.tables, 1):
            for j,row in enumerate(table.rows[1:], 1):
                rows[f"T{i}-{j}"] = " | ".join(c.text for c in row.cells)
        self.encoder = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
        self.index = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False)).get_or_create_collection("garbage_rows_v2")
        self.index.upsert(ids=list(rows), documents=list(rows.values()),
                          embeddings=self.encode(list(rows.values())))

    def encode(self, texts):
        return self.encoder.encode(texts, normalize_embeddings=True).tolist()

    def search(self, question):
        r = self.index.query(query_embeddings=self.encode([question]), n_results=4)
        return dict(zip(r["ids"][0], r["documents"][0]))
