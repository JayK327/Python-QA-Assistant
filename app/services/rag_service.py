import logging
from typing import Optional

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings
from app.models.schemas import AskResponse, SourceDoc
from app.services.ingestion import build_vectorstore

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a Python programming expert assistant. Use the retrieved Stack Overflow Q&A context below to answer the user's question accurately and concisely.

Guidelines:
- Answer based on the provided context when relevant
- If the context doesn't directly answer the question, use your general Python knowledge but say so
- Include code examples when helpful
- Be direct and practical

Context:
{context}

Question: {question}

Answer:"""


class RAGService:
    def __init__(self):
        self._vectorstore: Optional[Chroma] = None
        self._qa_chain: Optional[RetrievalQA] = None
        self._ready = False

    async def initialize(self):
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
            )
            self._vectorstore = build_vectorstore(embeddings)

            llm = ChatGroq(
                model=settings.GROQ_MODEL,
                groq_api_key=settings.GROQ_API_KEY,
                temperature=0.2,
            )

            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template=SYSTEM_PROMPT,
            )

            self._qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=self._vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": settings.TOP_K_RESULTS},
                ),
                return_source_documents=True,
                chain_type_kwargs={"prompt": prompt},
            )
            self._ready = True
            logger.info("RAG service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RAG service: {e}")
            raise

    def is_ready(self) -> bool:
        return self._ready

    def doc_count(self) -> int:
        if not self._vectorstore:
            return 0
        try:
            return self._vectorstore._collection.count()
        except Exception:
            return -1

    async def ask(self, question: str, top_k: Optional[int] = None) -> AskResponse:
        if not self._ready or not self._qa_chain:
            raise RuntimeError("RAG service not initialized")

        retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k or settings.TOP_K_RESULTS},
        )
        self._qa_chain.retriever = retriever

        result = await self._qa_chain.ainvoke({"query": question})

        sources = []
        seen = set()
        for doc in result.get("source_documents", []):
            qid = doc.metadata.get("question_id", "unknown")
            if qid in seen:
                continue
            seen.add(qid)
            sources.append(
                SourceDoc(
                    question_id=qid,
                    title=doc.metadata.get("title", ""),
                    score=0.0,
                )
            )

        return AskResponse(
            question=question,
            answer=result["result"],
            sources=sources[:3],
            model=settings.GROQ_MODEL,
        )


rag_service = RAGService()
