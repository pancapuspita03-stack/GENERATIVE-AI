import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

from openai import OpenAI
from dotenv import load_dotenv

MODULE_DIR = Path(__file__).resolve().parent


def _load_sibling_module(module_name: str, filename: str) -> ModuleType:
    module_path = MODULE_DIR / filename
    spec = spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Tidak dapat memuat modul: {module_path}")

    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


chunking_fixed = _load_sibling_module("rag_chunking_fixed", "15.2 Strategy 1.py")
chunking_recursive = _load_sibling_module("rag_chunking_recursive", "15.2 Strategy 2.py")
chunking_sentence = _load_sibling_module("rag_chunking_sentence", "15.2 Strategy 3.py")
indexing = _load_sibling_module(
    "rag_indexing",
    "15.3 Embedding and Indexing Pipeline.py",
)
retrieval = _load_sibling_module("rag_retrieval", "15.4 The Retrieval Pipeline.py")
prompting = _load_sibling_module(
    "rag_prompting",
    "15.5 Context Injection and Prompt Construction.py",
)
reranking = _load_sibling_module("rag_reranking", "15.6 Reranking.py")

Chunk = indexing.Chunk
RAGIndexer = indexing.RAGIndexer
RAGRetriever = retrieval.RAGRetriever
RAGPromptBuilder = prompting.RAGPromptBuilder
fixed_char_chunk = chunking_fixed.fixed_char_chunk
recursive_split = chunking_recursive.recursive_split
sentence_chunk = chunking_sentence.sentence_chunk
retrieve_and_rerank = reranking.retrieve_and_rerank

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
openai_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """
    def __init__(
        self,
        indexer: "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        if len(texts) != len(doc_ids):
            raise ValueError("texts dan doc_ids harus memiliki jumlah elemen yang sama.")

        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "recursive":
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            else:
                raise ValueError(
                    "strategy harus salah satu dari: 'fixed', 'sentence', atau 'recursive'."
                )
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "openai/gpt-4o-mini",
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
                metadata_filter=metadata_filter,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        response = openai_client.chat.completions.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"doc_id": c.doc_id, "chunk_index": c.chunk_index,
                 "text": c.text, "score": c.score}
                for c in chunks
            ],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    persist_dir = "/tmp/rag_index"
    collection_name = "rag_e2e_demo"

    indexer = RAGIndexer(collection_name, persist_dir=persist_dir)
    retriever = RAGRetriever(indexer.collection)
    pipeline = RAGPipeline(
        indexer=indexer,
        retriever=retriever,
        use_reranking=False,
        final_k=3,
    )

    pipeline.add_documents(
        texts=[
            (
                "Retrieval-Augmented Generation (RAG) menggabungkan pencarian "
                "informasi dari dokumen dengan generasi jawaban oleh model bahasa. "
                "Retriever mencari potongan dokumen yang relevan, lalu generator "
                "menggunakan potongan tersebut sebagai konteks untuk menjawab."
            ),
            (
                "Chunking membagi dokumen panjang menjadi potongan yang lebih kecil. "
                "Setiap potongan diubah menjadi embedding dan disimpan dalam vector "
                "database agar dapat dicari berdasarkan kemiripan makna."
            ),
        ],
        doc_ids=["rag_intro", "chunking_intro"],
        strategy="recursive",
        chunk_size=300,
        overlap=40,
    )

    result = pipeline.query("Bagaimana RAG menggunakan dokumen untuk menjawab?")
    print(f"Pertanyaan: {result['question']}")
    print(f"\nJawaban: {result['answer']}")
    print(f"\nJumlah chunk yang digunakan: {result['chunks_used']}")
    print("Sumber:")
    for source in result["sources"]:
        print(
            f"- {source['doc_id']} (chunk {source['chunk_index']}, "
            f"score {source['score']:.4f})"
        )