# RAG Workflow Implementation Guide
## Python Implementation

---

## Executive Summary

This document provides a comprehensive technical implementation guide for building a Retrieval-Augmented Generation (RAG) workflow to process PDF documents and handle user queries using Python. The implementation covers PDF extraction, intelligent chunking strategies, vector embeddings, and retrieval mechanisms optimized for production environments.

---

## Table of Contents

1. [Understanding RAG Architecture](#1-understanding-rag-architecture)
2. [PDF Extraction Technologies](#2-pdf-extraction-technologies)
3. [Chunking Strategies and Best Practices](#3-chunking-strategies-and-best-practices)
4. [Embedding and Vector Database Selection](#4-embedding-and-vector-database-selection)
5. [Complete Python Implementation](#5-complete-python-implementation)
6. [Performance Optimization and Scaling](#6-performance-optimization-and-scaling)
7. [Testing and Monitoring](#7-testing-and-monitoring)

---

## 1. Understanding RAG Architecture

### 1.1 Core Components

A RAG system consists of four primary components working in concert:

- **Document Processing Pipeline**: Extracts and preprocesses content from PDF files, handling various formats including text, tables, and images.

- **Chunking Engine**: Intelligently splits documents into semantically coherent segments optimized for retrieval and context windows.

- **Embedding System**: Converts text chunks into high-dimensional vector representations capturing semantic meaning.

- **Vector Database**: Stores embeddings with metadata and provides efficient similarity search capabilities.

### 1.2 Data Flow Architecture

The RAG workflow follows this sequence:

1. **Ingestion Phase**: PDF documents are uploaded and validated for processing.

2. **Extraction Phase**: Text, tables, and metadata are extracted from PDFs using specialized libraries.

3. **Chunking Phase**: Extracted content is split into overlapping chunks with preserved context.

4. **Embedding Phase**: Each chunk is converted to a vector embedding using a language model.

5. **Storage Phase**: Embeddings and metadata are persisted in a vector database.

6. **Query Phase**: User queries are embedded and matched against stored vectors.

7. **Generation Phase**: Retrieved contexts are passed to an LLM to generate responses.

---

## 2. PDF Extraction Technologies

### 2.1 Library Comparison

| Library | Speed | Accuracy | Tables | Best Use |
|---------|-------|----------|--------|----------|
| PyMuPDF | Excellent | Excellent | Yes | Production RAG |
| Unstructured | Good | Excellent | Yes | Complex layouts |
| PyPDF2 | Good | Fair | No | Simple PDFs |
| pdfplumber | Fair | Good | Yes | Table extraction |

### 2.2 Recommended Technology Stack

#### Primary: PyMuPDF (fitz)

PyMuPDF provides the best balance of speed, accuracy, and feature completeness. It handles complex PDFs with mixed content types effectively and offers granular control over extraction.

- **Key advantages**: Fast C-based implementation, excellent table detection, image extraction, and metadata preservation
- **Use cases**: Production RAG systems requiring high throughput and accuracy
- **Installation**: `pip install PyMuPDF`

#### Secondary: Unstructured

For PDFs requiring advanced document intelligence, layout analysis, and element classification, Unstructured provides superior results through ML-based processing.

- **Key advantages**: Automatic element classification, superior layout preservation, handles scanned documents via OCR
- **Use cases**: Complex documents with intricate layouts, forms, or mixed content requiring semantic understanding
- **Installation**: `pip install unstructured[pdf]`

---

## 3. Chunking Strategies and Best Practices

### 3.1 Fundamental Principles

Effective chunking balances three competing objectives:

- **Semantic Coherence**: Each chunk should represent a complete thought or concept
- **Context Preservation**: Maintain sufficient context for accurate retrieval and understanding
- **Optimal Size**: Balance between granularity and context window constraints

### 3.2 Recommended Chunking Parameters

| Document Type | Chunk Size | Overlap | Strategy |
|---------------|------------|---------|----------|
| Technical docs | 500-800 tokens | 100-150 tokens | Recursive |
| Academic papers | 800-1200 tokens | 150-200 tokens | Semantic |
| Legal documents | 600-1000 tokens | 200-250 tokens | Document-aware |
| General content | 800-1000 tokens | 150-200 tokens | Recursive |

### 3.3 Advanced Chunking Strategies

#### 1. Semantic Chunking

Uses embedding similarity to identify natural breakpoints in content. Produces variable-length chunks aligned with topic boundaries.

- **Advantages**: Superior semantic coherence, natural topic boundaries
- **Disadvantages**: Higher computational cost, variable chunk sizes
- **Best for**: Academic papers, research documents, narrative content

#### 2. Recursive Character Splitting

Hierarchically splits text by attempting separators in order (paragraphs, sentences, words) until target size is achieved.

- **Advantages**: Fast, predictable, preserves document structure
- **Disadvantages**: May split mid-concept, less semantic awareness
- **Best for**: General documents, technical manuals, structured content

#### 3. Document-Aware Chunking

Respects document structure (sections, chapters, headings) to create chunks aligned with author-defined boundaries.

- **Advantages**: Preserves logical structure, maintains context hierarchies
- **Disadvantages**: Highly variable sizes, may create oversized chunks
- **Best for**: Books, reports, documentation with clear hierarchical structure

### 3.4 Overlap Strategy

Chunk overlap prevents information loss at boundaries and improves retrieval recall. The overlap region creates redundancy that captures cross-boundary context.

**Recommended overlap**: 10-20% of chunk size (e.g., 100-200 tokens for 1000-token chunks)

- **Benefits**: Captures context spanning chunk boundaries, improves retrieval completeness
- **Trade-offs**: Increased storage requirements, potential duplicate information in results

---

## 4. Embedding and Vector Database Selection

### 4.1 Embedding Model Selection

#### Recommended Models (2025):

| Model | Dimensions | Performance | Cost | Best For |
|-------|------------|-------------|------|----------|
| all-MiniLM-L6-v2 | 384 | Fast | Free | Development |
| text-embedding-3-small | 1536 | Excellent | Low | Production |
| embed-english-v3.0 | 1024 | Excellent | Medium | Production |
| e5-large-v2 | 1024 | Very Good | Free | Self-hosted |

### 4.2 Vector Database Selection

| Database | Type | Scale | Deployment | Best For |
|----------|------|-------|------------|----------|
| Chroma | Embedded | Small-Medium | Local | Development |
| Pinecone | Managed | Large | Cloud | Production |
| Qdrant | Self-hosted | Large | Any | Flexibility |
| Weaviate | Both | Large | Any | Hybrid search |
| FAISS | Library | Medium | Local | Research |

### 4.3 Selection Criteria

Choose your vector database based on:

- **Development/Prototyping**: Chroma or FAISS for quick setup and local development
- **Production/Scale**: Pinecone or Weaviate for managed services with high availability
- **Self-Hosted**: Qdrant or Milvus for complete control and data sovereignty
- **Hybrid Search**: Weaviate or Qdrant when combining vector and keyword search

---

## 5. Complete Python Implementation

### 5.1 Project Structure

```
rag_workflow/
├── src/
│   ├── config.py              # Config loading and model filtering (enabled flags)
│   ├── extractors/
│   │   ├── __init__.py
│   │   ├── pdf_extractor.py
│   │   └── table_extractor.py
│   ├── chunking/
│   │   ├── __init__.py
│   │   ├── base_chunker.py
│   │   ├── recursive_chunker.py
│   │   └── semantic_chunker.py
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedding_service.py
│   ├── generation/
│   │   ├── __init__.py
│   │   └── model_router.py     # LLM routing (OpenRouter, OpenAI, etc.)
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── vector_db.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── retriever.py
│   └── pipeline/
│       ├── __init__.py
│       └── rag_pipeline.py
├── tests/
├── config/
│   └── config.yaml
├── requirements.txt
├── main.py
├── README.md
└── rag_python_implementation.md
```

### 5.1.1 Configuration-Driven Model Selection

The system uses `config/config.yaml` to control which embedding providers and LLM routes are available. **Only models with `enabled: true` are used.** This allows you to:

- Enable/disable specific embedding providers (sentence_transformers, openai, cohere)
- Enable/disable specific LLM routes (openrouter, openai, deepseek, kimi, etc.)
- Set per-provider model names and API settings

**Embedding configuration example:**

```yaml
rag:
  embeddings:
    default: sentence_transformers
    batch_size: 32
    providers:
      sentence_transformers:
        model_name: sentence-transformers/all-MiniLM-L6-v2
        enabled: true
      openai:
        model_name: text-embedding-3-small
        enabled: false
      cohere:
        model_name: embed-english-v3.0
        enabled: false
```

**LLM generation configuration example:**

```yaml
rag:
  generation:
    route: openrouter
    temperature: 0.2
    max_output_tokens: 800
    routes:
      openrouter:
        model: openai/gpt-4o-mini
        base_url: https://openrouter.ai/api/v1
        api_key_env: OPENROUTER_API_KEY
        enabled: true
      openai:
        model: gpt-4o-mini
        base_url: https://api.openai.com/v1
        api_key_env: OPENAI_API_KEY
        enabled: false
```

The CLI `--embedding-provider` and `--llm-route` choices are dynamically built from enabled providers/routes only.

### 5.2 Dependencies (requirements.txt)

```txt
# Core PDF Processing
PyMuPDF>=1.23.0
unstructured[pdf]>=0.11.0
pdfplumber>=0.10.0

# Text Processing and Chunking
langchain>=0.1.0
langchain-community>=0.0.13
tiktoken>=0.5.0

# Embeddings
sentence-transformers>=2.2.0
openai>=1.0.0
cohere>=4.0.0

# Vector Databases
chromadb>=0.4.0
faiss-cpu>=1.7.4
qdrant-client>=1.7.0
pinecone-client>=3.0.0
weaviate-client>=3.25.0

# Utilities
python-dotenv>=1.0.0
pydantic>=2.0.0
numpy>=1.24.0
pandas>=2.0.0
tqdm>=4.65.0
loguru>=0.7.0
PyYAML>=6.0.0

# Optional: OCR support
pytesseract>=0.3.10
pdf2image>=1.16.0
```

### 5.3 Core Implementation

#### PDF Extractor (src/extractors/pdf_extractor.py)

```python
import fitz  # PyMuPDF
from typing import Dict, List, Optional
from dataclasses import dataclass
from loguru import logger

@dataclass
class ExtractedContent:
    """Container for extracted PDF content"""
    text: str
    metadata: Dict
    page_number: int
    images: List[bytes] = None
    tables: List[Dict] = None

class PDFExtractor:
    """Advanced PDF extraction using PyMuPDF"""
    
    def __init__(self, extract_images: bool = False, extract_tables: bool = True):
        self.extract_images = extract_images
        self.extract_tables = extract_tables
    
    def extract(self, pdf_path: str) -> List[ExtractedContent]:
        """
        Extract text, tables, and optionally images from PDF
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of ExtractedContent objects, one per page
        """
        logger.info(f"Extracting content from {pdf_path}")
        extracted_pages = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extract text with layout preservation
                text = page.get_text("text", sort=True)
                
                # Extract metadata
                metadata = {
                    "source": pdf_path,
                    "page": page_num + 1,
                    "total_pages": len(doc),
                    "width": page.rect.width,
                    "height": page.rect.height
                }
                
                # Extract tables if enabled
                tables = None
                if self.extract_tables:
                    tables = self._extract_tables(page)
                
                # Extract images if enabled
                images = None
                if self.extract_images:
                    images = self._extract_images(page)
                
                extracted_pages.append(ExtractedContent(
                    text=text,
                    metadata=metadata,
                    page_number=page_num + 1,
                    images=images,
                    tables=tables
                ))
            
            doc.close()
            logger.info(f"Successfully extracted {len(extracted_pages)} pages")
            return extracted_pages
            
        except Exception as e:
            logger.error(f"Error extracting PDF: {e}")
            raise
    
    def _extract_tables(self, page) -> List[Dict]:
        """Extract tables from page using PyMuPDF's table detection"""
        tables = []
        table_finder = page.find_tables()
        
        for table in table_finder.tables:
            table_data = {
                "bbox": table.bbox,
                "data": table.extract(),
                "row_count": table.row_count,
                "col_count": table.col_count
            }
            tables.append(table_data)
        
        return tables if tables else None
    
    def _extract_images(self, page) -> List[bytes]:
        """Extract images from page"""
        images = []
        image_list = page.get_images()
        
        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = page.parent.extract_image(xref)
            images.append(base_image["image"])
        
        return images if images else None
```

#### Chunking Implementation (src/chunking/recursive_chunker.py)

```python
from typing import List, Dict, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
import tiktoken
from loguru import logger

class RecursiveChunker:
    """
    Implements recursive character splitting with intelligent separators
    and token-aware chunking
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        model_name: str = "gpt-3.5-turbo",
        separators: Optional[List[str]] = None
    ):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target size in tokens
            chunk_overlap: Overlap between chunks in tokens
            model_name: Model name for tokenizer
            separators: Custom separators (optional)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize tokenizer
        try:
            self.tokenizer = tiktoken.encoding_for_model(model_name)
        except KeyError:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Default separators in order of preference
        if separators is None:
            separators = [
                "\n\n",  # Paragraph breaks
                "\n",     # Line breaks
                ". ",      # Sentence endings
                "! ",
                "? ",
                "; ",
                ": ",
                ", ",
                " ",       # Words
                ""         # Characters
            ]
        
        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=self.tokenizer.name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=self._token_length
        )
    
    def _token_length(self, text: str) -> int:
        """Calculate token count"""
        return len(self.tokenizer.encode(text))
    
    def chunk(
        self,
        text: str,
        metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Input text to chunk
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        if not text.strip():
            logger.warning("Empty text provided for chunking")
            return []
        
        # Split text
        chunks = self.splitter.split_text(text)
        logger.info(f"Created {len(chunks)} chunks from input text")
        
        # Create chunk objects with metadata
        result = []
        for idx, chunk in enumerate(chunks):
            chunk_metadata = {
                "chunk_id": idx,
                "chunk_size": self._token_length(chunk),
                **(metadata or {})
            }
            
            result.append({
                "text": chunk,
                "metadata": chunk_metadata
            })
        
        return result
    
    def chunk_documents(
        self,
        documents: List[Dict]
    ) -> List[Dict]:
        """
        Chunk multiple documents while preserving metadata
        
        Args:
            documents: List of dicts with 'text' and 'metadata' keys
            
        Returns:
            Flattened list of chunks from all documents
        """
        all_chunks = []
        
        for doc in documents:
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            
            chunks = self.chunk(text, metadata)
            all_chunks.extend(chunks)
        
        logger.info(f"Chunked {len(documents)} documents into {len(all_chunks)} total chunks")
        return all_chunks
```

#### Semantic Chunker (src/chunking/semantic_chunker.py)

```python
from typing import List, Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from loguru import logger

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

class SemanticChunker:
    """
    Creates chunks based on semantic similarity between sentences
    """
    
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.5,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2000
    ):
        """
        Initialize semantic chunker
        
        Args:
            embedding_model: Model for sentence embeddings
            similarity_threshold: Threshold for creating new chunks
            min_chunk_size: Minimum characters per chunk
            max_chunk_size: Maximum characters per chunk
        """
        self.model = SentenceTransformer(embedding_model)
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        
        logger.info(f"Initialized SemanticChunker with {embedding_model}")
    
    def chunk(
        self,
        text: str,
        metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Chunk text based on semantic similarity
        
        Args:
            text: Input text
            metadata: Optional metadata
            
        Returns:
            List of semantically coherent chunks
        """
        # Split into sentences
        sentences = nltk.sent_tokenize(text)
        
        if len(sentences) < 2:
            return [{
                "text": text,
                "metadata": {**(metadata or {}), "chunk_id": 0}
            }]
        
        # Generate embeddings
        embeddings = self.model.encode(sentences)
        
        # Calculate similarities between consecutive sentences
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = cosine_similarity(
                embeddings[i].reshape(1, -1),
                embeddings[i + 1].reshape(1, -1)
            )[0][0]
            similarities.append(sim)
        
        # Find breakpoints where similarity drops below threshold
        breakpoints = [0]
        current_chunk_size = len(sentences[0])
        
        for i, sim in enumerate(similarities):
            sentence_length = len(sentences[i + 1])
            
            # Create breakpoint if:
            # 1. Similarity is below threshold AND current chunk is above min size
            # 2. Current chunk would exceed max size
            if ((sim < self.similarity_threshold and 
                 current_chunk_size >= self.min_chunk_size) or
                (current_chunk_size + sentence_length > self.max_chunk_size)):
                breakpoints.append(i + 1)
                current_chunk_size = sentence_length
            else:
                current_chunk_size += sentence_length
        
        breakpoints.append(len(sentences))
        
        # Create chunks
        chunks = []
        for i in range(len(breakpoints) - 1):
            start = breakpoints[i]
            end = breakpoints[i + 1]
            
            chunk_text = " ".join(sentences[start:end])
            chunk_metadata = {
                "chunk_id": i,
                "sentence_count": end - start,
                "semantic_chunk": True,
                **(metadata or {})
            }
            
            chunks.append({
                "text": chunk_text,
                "metadata": chunk_metadata
            })
        
        logger.info(f"Created {len(chunks)} semantic chunks from {len(sentences)} sentences")
        return chunks
```

#### Embedding Service (src/embeddings/embedding_service.py)

```python
from typing import List, Optional, Union
import numpy as np
from sentence_transformers import SentenceTransformer
import openai
import cohere
from loguru import logger
from enum import Enum

class EmbeddingProvider(Enum):
    """Supported embedding providers"""
    SENTENCE_TRANSFORMERS = "sentence_transformers"
    OPENAI = "openai"
    COHERE = "cohere"

class EmbeddingService:
    """
    Unified interface for multiple embedding providers
    """
    
    def __init__(
        self,
        provider: EmbeddingProvider = EmbeddingProvider.SENTENCE_TRANSFORMERS,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        batch_size: int = 32
    ):
        """
        Initialize embedding service
        
        Args:
            provider: Embedding provider to use
            model_name: Specific model name
            api_key: API key for commercial providers
            batch_size: Batch size for processing
        """
        self.provider = provider
        self.batch_size = batch_size
        self.dimension = None
        
        # Initialize based on provider
        if provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            model_name = model_name or "sentence-transformers/all-MiniLM-L6-v2"
            self.model = SentenceTransformer(model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Initialized Sentence Transformers: {model_name}")
            
        elif provider == EmbeddingProvider.OPENAI:
            if not api_key:
                raise ValueError("API key required for OpenAI")
            openai.api_key = api_key
            self.model_name = model_name or "text-embedding-3-small"
            self.dimension = 1536  # Default for text-embedding-3-small
            logger.info(f"Initialized OpenAI: {self.model_name}")
            
        elif provider == EmbeddingProvider.COHERE:
            if not api_key:
                raise ValueError("API key required for Cohere")
            self.client = cohere.Client(api_key)
            self.model_name = model_name or "embed-english-v3.0"
            self.dimension = 1024  # Default for embed-english-v3.0
            logger.info(f"Initialized Cohere: {self.model_name}")
    
    def embed_documents(
        self,
        texts: List[str],
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for multiple documents
        
        Args:
            texts: List of text strings
            show_progress: Show progress bar
            
        Returns:
            Numpy array of embeddings (n_docs x dimension)
        """
        if not texts:
            return np.array([])
        
        logger.info(f"Embedding {len(texts)} documents")
        
        if self.provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True
            )
            
        elif self.provider == EmbeddingProvider.OPENAI:
            embeddings = self._embed_openai(texts)
            
        elif self.provider == EmbeddingProvider.COHERE:
            embeddings = self._embed_cohere(texts)
        
        logger.info(f"Generated embeddings with shape {embeddings.shape}")
        return embeddings
    
    def embed_query(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single query
        
        Args:
            text: Query text
            
        Returns:
            Numpy array embedding (dimension,)
        """
        if self.provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True
            )
            
        elif self.provider == EmbeddingProvider.OPENAI:
            embedding = self._embed_openai([text])[0]
            
        elif self.provider == EmbeddingProvider.COHERE:
            embedding = self._embed_cohere([text], input_type="search_query")[0]
        
        return embedding
    
    def _embed_openai(self, texts: List[str]) -> np.ndarray:
        """Embed using OpenAI API"""
        embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            
            response = openai.embeddings.create(
                model=self.model_name,
                input=batch
            )
            
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
        
        return np.array(embeddings)
    
    def _embed_cohere(
        self,
        texts: List[str],
        input_type: str = "search_document"
    ) -> np.ndarray:
        """Embed using Cohere API"""
        embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            
            response = self.client.embed(
                texts=batch,
                model=self.model_name,
                input_type=input_type
            )
            
            embeddings.extend(response.embeddings)
        
        return np.array(embeddings)
```

#### Vector Database Interface (src/vectorstore/vector_db.py)

```python
from typing import List, Dict, Optional, Tuple
import numpy as np
from abc import ABC, abstractmethod
import chromadb
from chromadb.config import Settings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import pinecone
from loguru import logger

class VectorDatabase(ABC):
    """Abstract base class for vector databases"""
    
    @abstractmethod
    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: List[Dict],
        ids: Optional[List[str]] = None
    ) -> None:
        """Add documents with embeddings"""
        pass
    
    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """Search for similar documents"""
        pass
    
    @abstractmethod
    def delete(self, ids: List[str]) -> None:
        """Delete documents by IDs"""
        pass

class ChromaDB(VectorDatabase):
    """ChromaDB implementation"""
    
    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: str = "./chroma_db"
    ):
        """Initialize ChromaDB"""
        self.client = chromadb.Client(Settings(
            persist_directory=persist_directory,
            anonymized_telemetry=False
        ))
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info(f"Initialized ChromaDB collection: {collection_name}")
    
    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: List[Dict],
        ids: Optional[List[str]] = None
    ) -> None:
        """Add documents to ChromaDB"""
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]
        
        # Extract text and metadata
        texts = [doc["text"] for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]
        
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Added {len(documents)} documents to ChromaDB")
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """Search ChromaDB"""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=filter_dict
        )
        
        # Format results
        formatted = []
        for i in range(len(results['ids'][0])):
            formatted.append({
                "id": results['ids'][0][i],
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "score": results['distances'][0][i]
            })
        
        return formatted
    
    def delete(self, ids: List[str]) -> None:
        """Delete documents from ChromaDB"""
        self.collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} documents")

class QdrantDB(VectorDatabase):
    """Qdrant implementation"""
    
    def __init__(
        self,
        collection_name: str = "rag_documents",
        host: str = "localhost",
        port: int = 6333,
        vector_size: int = 384
    ):
        """Initialize Qdrant"""
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        
        # Create collection if doesn't exist
        collections = self.client.get_collections().collections
        if collection_name not in [c.name for c in collections]:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE
                )
            )
        
        logger.info(f"Initialized Qdrant collection: {collection_name}")
    
    def add_documents(
        self,
        embeddings: np.ndarray,
        documents: List[Dict],
        ids: Optional[List[str]] = None
    ) -> None:
        """Add documents to Qdrant"""
        if ids is None:
            ids = list(range(len(documents)))
        
        points = []
        for i, (embedding, doc) in enumerate(zip(embeddings, documents)):
            points.append(PointStruct(
                id=ids[i],
                vector=embedding.tolist(),
                payload={
                    "text": doc["text"],
                    **doc.get("metadata", {})
                }
            ))
        
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        
        logger.info(f"Added {len(documents)} documents to Qdrant")
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """Search Qdrant"""
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding.tolist(),
            limit=top_k,
            query_filter=filter_dict
        )
        
        formatted = []
        for result in results:
            formatted.append({
                "id": result.id,
                "text": result.payload.get("text"),
                "metadata": {k: v for k, v in result.payload.items() if k != "text"},
                "score": result.score
            })
        
        return formatted
    
    def delete(self, ids: List[str]) -> None:
        """Delete documents from Qdrant"""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=ids
        )
        logger.info(f"Deleted {len(ids)} documents")
```

#### Complete RAG Pipeline (src/pipeline/rag_pipeline.py)

```python
from typing import List, Dict, Optional
from pathlib import Path
from loguru import logger
from ..extractors.pdf_extractor import PDFExtractor
from ..chunking.recursive_chunker import RecursiveChunker
from ..embeddings.embedding_service import EmbeddingService, EmbeddingProvider
from ..vectorstore.vector_db import VectorDatabase, ChromaDB
import uuid

class RAGPipeline:
    """
    End-to-end RAG pipeline orchestrating all components
    """
    
    def __init__(
        self,
        extractor: Optional[PDFExtractor] = None,
        chunker: Optional[RecursiveChunker] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_db: Optional[VectorDatabase] = None
    ):
        """
        Initialize RAG pipeline with components
        
        Args:
            extractor: PDF extraction component
            chunker: Text chunking component
            embedding_service: Embedding generation component
            vector_db: Vector database component
        """
        # Initialize default components if not provided
        self.extractor = extractor or PDFExtractor()
        self.chunker = chunker or RecursiveChunker()
        self.embedding_service = embedding_service or EmbeddingService(
            provider=EmbeddingProvider.SENTENCE_TRANSFORMERS
        )
        self.vector_db = vector_db or ChromaDB()
        
        logger.info("RAG Pipeline initialized")
    
    def ingest_pdf(
        self,
        pdf_path: str,
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Complete ingestion pipeline for a PDF document
        
        Args:
            pdf_path: Path to PDF file
            metadata: Additional metadata to attach
            
        Returns:
            Dictionary with ingestion statistics
        """
        logger.info(f"Starting ingestion for {pdf_path}")
        
        # Step 1: Extract content
        extracted_pages = self.extractor.extract(pdf_path)
        
        # Step 2: Prepare documents with metadata
        documents = []
        for page_content in extracted_pages:
            doc_metadata = {
                **page_content.metadata,
                **(metadata or {})
            }
            documents.append({
                "text": page_content.text,
                "metadata": doc_metadata
            })
        
        # Step 3: Chunk documents
        chunks = self.chunker.chunk_documents(documents)
        
        # Step 4: Generate embeddings
        chunk_texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_service.embed_documents(chunk_texts)
        
        # Step 5: Generate IDs and store in vector DB
        chunk_ids = [str(uuid.uuid4()) for _ in chunks]
        self.vector_db.add_documents(
            embeddings=embeddings,
            documents=chunks,
            ids=chunk_ids
        )
        
        stats = {
            "pdf_path": pdf_path,
            "pages_extracted": len(extracted_pages),
            "chunks_created": len(chunks),
            "embeddings_generated": len(embeddings),
            "status": "success"
        }
        
        logger.info(f"Ingestion complete: {stats}")
        return stats
    
    def ingest_directory(
        self,
        directory_path: str,
        file_pattern: str = "*.pdf",
        metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Ingest all PDFs from a directory
        
        Args:
            directory_path: Path to directory
            file_pattern: File pattern to match
            metadata: Metadata to attach to all documents
            
        Returns:
            List of ingestion statistics for each file
        """
        path = Path(directory_path)
        pdf_files = list(path.glob(file_pattern))
        
        logger.info(f"Found {len(pdf_files)} PDF files in {directory_path}")
        
        results = []
        for pdf_file in pdf_files:
            try:
                file_metadata = {
                    "filename": pdf_file.name,
                    **(metadata or {})
                }
                stats = self.ingest_pdf(str(pdf_file), file_metadata)
                results.append(stats)
            except Exception as e:
                logger.error(f"Error ingesting {pdf_file}: {e}")
                results.append({
                    "pdf_path": str(pdf_file),
                    "status": "error",
                    "error": str(e)
                })
        
        return results
    
    def query(
        self,
        query_text: str,
        top_k: int = 5,
        filter_dict: Optional[Dict] = None,
        return_scores: bool = True
    ) -> List[Dict]:
        """
        Query the RAG system
        
        Args:
            query_text: User query
            top_k: Number of results to return
            filter_dict: Optional metadata filters
            return_scores: Include similarity scores
            
        Returns:
            List of retrieved documents with metadata
        """
        logger.info(f"Processing query: {query_text}")
        
        # Generate query embedding
        query_embedding = self.embedding_service.embed_query(query_text)
        
        # Search vector database
        results = self.vector_db.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_dict=filter_dict
        )
        
        # Format results
        formatted_results = []
        for result in results:
            formatted = {
                "text": result["text"],
                "metadata": result["metadata"]
            }
            if return_scores:
                formatted["score"] = result["score"]
            
            formatted_results.append(formatted)
        
        logger.info(f"Retrieved {len(formatted_results)} results")
        return formatted_results
    
    def get_context_for_llm(
        self,
        query_text: str,
        top_k: int = 5,
        max_tokens: int = 3000
    ) -> str:
        """
        Retrieve and format context for LLM generation
        
        Args:
            query_text: User query
            top_k: Number of chunks to retrieve
            max_tokens: Maximum tokens in context
            
        Returns:
            Formatted context string
        """
        results = self.query(query_text, top_k=top_k, return_scores=False)
        
        # Build context with token limit
        context_parts = []
        total_tokens = 0
        
        for i, result in enumerate(results):
            chunk_text = result["text"]
            # Rough token estimate (4 chars ≈ 1 token)
            chunk_tokens = len(chunk_text) // 4
            
            if total_tokens + chunk_tokens > max_tokens:
                break
            
            context_parts.append(f"[Document {i+1}]\n{chunk_text}")
            total_tokens += chunk_tokens
        
        context = "\n\n".join(context_parts)
        
        logger.info(f"Built context with ~{total_tokens} tokens from {len(context_parts)} chunks")
        return context
```

#### Main Application (main.py)

The main CLI loads configuration from `config/config.yaml` and uses `src.config` to resolve enabled embedding providers and LLM routes. Only enabled models appear in CLI choices.

**Key commands:**
- `ingest` - Ingest PDF documents
- `query` - Vector similarity search (no LLM)
- `ask` - Full RAG: retrieve + generate answer via LLM

**Key CLI options:**
- `--embedding-provider` - Choices from enabled providers in config
- `--embedding-model` - Override model (default: from config for selected provider)
- `--llm-route` - Choices from enabled routes in config (ask command only)

Default values for embedding provider, model, batch size, and LLM route come from config. See [5.1.1 Configuration-Driven Model Selection](#511-configuration-driven-model-selection).

---

## 6. Performance Optimization and Scaling

### 6.1 Batch Processing Optimization

For large-scale document processing, implement batch processing with parallelization:

- **Parallel PDF Extraction**: Use multiprocessing to extract multiple PDFs simultaneously
- **Batch Embedding Generation**: Process embeddings in optimally-sized batches (32-64 documents)
- **Async Vector DB Operations**: Use asynchronous insertion for improved throughput

### 6.2 Caching Strategies

- Cache frequently queried embeddings to reduce computation
- Implement Redis or memory cache for query results
- Store pre-computed embeddings for common query patterns

### 6.3 Index Optimization

- **HNSW Parameters**: Tune M (16-64) and efConstruction (100-500) for quality-speed balance
- **Quantization**: Use product quantization to reduce memory by 8-16x with minimal accuracy loss
- **Filtering**: Pre-filter by metadata before vector search when possible

---

## 7. Testing and Monitoring

### 7.1 Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| Precision@K | Proportion of retrieved docs that are relevant | > 0.7 |
| Recall@K | Proportion of relevant docs that are retrieved | > 0.8 |
| MRR | Mean Reciprocal Rank of first relevant result | > 0.6 |
| NDCG@K | Normalized Discounted Cumulative Gain | > 0.7 |

### 7.2 Monitoring Dashboard

Track the following metrics in production:

- Query latency (p50, p95, p99)
- Retrieval accuracy and relevance scores
- Embedding generation throughput
- Vector database performance
- Error rates and failure modes

---

## Conclusion

This implementation guide provides a production-ready RAG system for PDF processing. The modular architecture allows for easy customization and scaling. Key considerations for deployment include choosing appropriate chunk sizes for your domain, selecting embedding models that balance cost and quality, implementing proper monitoring, and optimizing for your specific latency and throughput requirements.

For production deployments, consider implementing A/B testing for chunking strategies, monitoring retrieval quality metrics, implementing fallback mechanisms for API failures, and regularly evaluating and updating embedding models as newer versions become available.
