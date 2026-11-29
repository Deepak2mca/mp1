"""Demonstrate LangChain text chunking strategies.

Install the project dependencies, then run:
    python src/rag/text_chunking.py

The semantic example uses a small local lexical embedding. Replace it with a
production embedding provider when applying semantic chunking to real data.
"""

from __future__ import annotations

import re
from hashlib import sha256

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)


class LocalLexicalEmbeddings(Embeddings):
    """Create stable bag-of-words vectors without an external model or API."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero")
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[A-Za-z0-9]+", text.lower()):
            bucket = int.from_bytes(sha256(word.encode("utf-8")).digest()[:2], "big")
            vector[bucket % self.dimensions] += 1.0
        return vector


SAMPLE_MARKDOWN = """# Retrieval-Augmented Generation

RAG combines information retrieval with a language model. A retriever finds
relevant source passages before the model generates an answer.

## Chunking

Chunking divides documents into smaller pieces for indexing. Fixed-size chunks
are simple and predictable. Recursive splitting preserves paragraphs and
sentences where possible.

Semantic chunking compares neighboring passages to find topic changes. A
production system should use a high-quality sentence embedding model.

## Evaluation

Measure chunk quality with retrieval recall and answer correctness. Repeating a
small overlap can recover context, but overlap increases index size.

An alternative is to keep each document section as a chunk. This preserves
headings and domain structure.
"""


def show_chunks(title: str, chunks: list[Document]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    for index, chunk in enumerate(chunks, start=1):
        preview = " ".join(chunk.page_content.split())
        print(f"{index}. {preview[:180]}{'...' if len(preview) > 180 else ''}")
        if chunk.metadata:
            print(f"   metadata={chunk.metadata}")


def main() -> None:
    source_document = Document(
        page_content=SAMPLE_MARKDOWN,
        metadata={"source": "sample-rag-guide.md", "category": "RAG"},
    )

    # CharacterTextSplitter uses a separator and merges pieces to fit the limit.
    character_splitter = CharacterTextSplitter(
        separator=" ",
        chunk_size=180,
        chunk_overlap=30,
        length_function=len,
    )
    show_chunks(
        "Fixed-size character chunks (LangChain CharacterTextSplitter)",
        character_splitter.split_documents([source_document]),
    )

    # Recursive splitting tries paragraph, line, sentence, then word boundaries.
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=180,
        chunk_overlap=25,
        length_function=len,
    )
    show_chunks(
        "Recursive chunks (LangChain RecursiveCharacterTextSplitter)",
        recursive_splitter.split_documents([source_document]),
    )

    # TokenTextSplitter uses a model tokenizer from tiktoken.
    token_splitter = TokenTextSplitter(
        encoding_name="cl100k_base",
        chunk_size=45,
        chunk_overlap=8,
    )
    show_chunks(
        "Token chunks (LangChain TokenTextSplitter)",
        token_splitter.split_documents([source_document]),
    )

    # SemanticChunker finds boundaries from distances between adjacent embeddings.
    semantic_splitter = SemanticChunker(
        LocalLexicalEmbeddings(),
        breakpoint_threshold_type="percentile",
    )
    show_chunks(
        "Semantic chunks (LangChain SemanticChunker + local demo embeddings)",
        semantic_splitter.split_documents(
            [
                Document(
                    page_content=source_document.page_content.strip(),
                    metadata=source_document.metadata,
                )
            ]
        ),
    )

    # MarkdownHeaderTextSplitter preserves section titles in chunk metadata.
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "title"),
            ("##", "section"),
        ],
        strip_headers=False,
    )
    markdown_chunks = markdown_splitter.split_text(SAMPLE_MARKDOWN)
    for chunk in markdown_chunks:
        chunk.metadata["source"] = "sample-rag-guide.md"
    show_chunks(
        "Document/section chunks (LangChain MarkdownHeaderTextSplitter)",
        markdown_chunks,
    )


if __name__ == "__main__":
    main()
