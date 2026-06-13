import logging
import os
from pathlib import Path

import pandas as pd
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings

logger = logging.getLogger(__name__)


def _load_dataframes() -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(settings.DATA_PATH)
    questions_path = data_dir / settings.QUESTIONS_FILE
    answers_path = data_dir / settings.ANSWERS_FILE

    if not questions_path.exists() or not answers_path.exists():
        raise FileNotFoundError(
            f"Dataset files not found in {data_dir}. "
            "Download from https://www.kaggle.com/datasets/stackoverflow/pythonquestions"
        )

    questions = pd.read_csv(
        questions_path,
        usecols=["Id", "Title", "Body"],
        nrows=settings.MAX_INGEST_ROWS,
        encoding="latin-1",
    )
    answers = pd.read_csv(
        answers_path,
        usecols=["Id", "ParentId", "Score", "Body"],
        nrows=settings.MAX_INGEST_ROWS * 3,
        encoding="latin-1",
    )
    return questions, answers


def _build_documents(questions: pd.DataFrame, answers: pd.DataFrame) -> list[Document]:
    top_answers = (
        answers.sort_values("Score", ascending=False)
        .drop_duplicates(subset="ParentId", keep="first")
        .set_index("ParentId")
    )

    docs = []
    for _, row in questions.iterrows():
        qid = str(row["Id"])
        title = str(row["Title"]) if pd.notna(row["Title"]) else ""
        body = str(row["Body"]) if pd.notna(row["Body"]) else ""

        answer_body = ""
        if row["Id"] in top_answers.index:
            answer_body = str(top_answers.loc[row["Id"], "Body"])

        content = f"Question: {title}\n\n{body}"
        if answer_body:
            content += f"\n\nAnswer:\n{answer_body}"

        docs.append(
            Document(
                page_content=content,
                metadata={"question_id": qid, "title": title},
            )
        )

    logger.info(f"Built {len(docs)} documents from dataset")
    return docs


def build_vectorstore(embeddings: HuggingFaceEmbeddings) -> Chroma:
    persist_dir = settings.CHROMA_PERSIST_DIR

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        logger.info("Loading existing ChromaDB index from disk")
        return Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )

    logger.info("No existing index found — building from dataset...")
    questions, answers = _load_dataframes()
    raw_docs = _build_documents(questions, answers)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " "],
    )
    split_docs = splitter.split_documents(raw_docs)
    logger.info(f"Split into {len(split_docs)} chunks — ingesting to ChromaDB...")

    batch_size = 500
    vectorstore = None
    for i in range(0, len(split_docs), batch_size):
        batch = split_docs[i : i + batch_size]
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                collection_name=settings.CHROMA_COLLECTION_NAME,
                persist_directory=persist_dir,
            )
        else:
            vectorstore.add_documents(batch)
        logger.info(f"Ingested {min(i + batch_size, len(split_docs))}/{len(split_docs)} chunks")

    return vectorstore
