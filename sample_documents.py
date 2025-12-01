"""Sample documents - Single source of truth."""

from data_models import Document

SAMPLE_DOCUMENTS = {
    "rag": Document(
        docid="rag",
        title="Retrieval-Augmented Generation (RAG)",
        content="""Retrieval-Augmented Generation (RAG) is a technique that enhances 
large language models (LLMs) by combining them with information retrieval systems. 

RAG works by first retrieving relevant documents or passages from a knowledge base, 
then using those retrieved documents as context for the LLM to generate answers. 
This approach addresses key limitations of traditional LLMs, such as outdated knowledge 
and hallucinations.

The RAG process typically involves three main stages:
1. Retrieval: When a user asks a question, the system searches a vector database 
   or document store to find relevant information.
2. Augmentation: The retrieved documents are added to the prompt as context.
3. Generation: The LLM generates an answer based on both its training data and 
   the retrieved context.

RAG improves accuracy by grounding responses in factual, up-to-date information 
from external sources rather than relying solely on the model's training data. 
It's particularly useful for domain-specific applications where the LLM needs 
access to specialized or frequently updated information.

Key benefits of RAG include:
- Access to current information without retraining
- Reduced hallucinations through grounded generation
- Domain-specific knowledge integration
- Transparent sourcing of information

Common RAG implementations use vector embeddings to encode documents and queries, 
then retrieve the most semantically similar documents using similarity search in 
vector databases like FAISS, Pinecone, or Weaviate.""",
        source="RAG documentation"
    ),
    
    "arima": Document(
        docid="arima",
        title="ARIMA Models",
        content="""ARIMA (AutoRegressive Integrated Moving Average) is a statistical 
method for analyzing and forecasting time series data. It combines autoregressive, 
differencing, and moving average terms.

ARIMA(p,d,q) parameters:
- p: AR order (number of lags)
- d: Differencing order (to make stationary)
- q: MA order (moving average terms)

Example usage with Python:
from statsmodels.tsa.arima.model import ARIMA
model = ARIMA(data, order=(1, 1, 1))
fitted = model.fit()
forecast = fitted.get_forecast(steps=10)

ARIMA is useful for time series that have trend and seasonality.""",
        source="statsmodels docs"
    ),
    
    "timeseries": Document(
        docid="timeseries",
        title="Time Series Analysis",
        content="""Time series analysis involves studying data points collected over time.

Key concepts include:
- Stationarity: Mean and variance are constant over time
- Trend: Long-term direction of the data
- Seasonality: Regular patterns that repeat
- Autocorrelation: Relationship between observations at different times

Methods for analysis:
1. Classical decomposition
2. ARIMA models
3. Exponential smoothing
4. Neural networks
5. Transformer models

Time series forecasting has applications in finance, weather prediction, 
demand forecasting, and anomaly detection.""",
        source="time series guide"
    ),
    
    "embeddings": Document(
        docid="embeddings",
        title="Text Embeddings",
        content="""Text embeddings convert words and documents into dense 
vector representations.

Types of embeddings:
- Word2Vec: Uses skip-gram or CBOW
- GloVe: Global vectors for word representation
- FastText: Subword information
- BERT: Bidirectional transformers
- Sentence-BERT: Sentence-level embeddings

Embeddings capture semantic meaning - similar words have similar vectors. 
Cosine similarity measures distance between embeddings.

Applications: Search, clustering, classification, recommendation systems.""",
        source="embedding tutorial"
    )
}

def get_sample_documents():
    """Get all sample documents."""
    return SAMPLE_DOCUMENTS

def add_custom_document(doc: Document):
    """Add a custom document to samples."""
    SAMPLE_DOCUMENTS[doc.docid] = doc