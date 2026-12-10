
import os
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from groq import Groq

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
REFUSAL = "I could not find this information in the provided dataset."


class DatasetRAG:
    """CSV-backed RAG pipeline using Sentence Transformers, NumPy, and Groq."""

    def __init__(
        self,
        csv_path: str = "data/college_faq.csv",
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        groq_model: str = DEFAULT_MODEL,
        similarity_threshold: float = 0.30,
    ):
        self.csv_path = csv_path
        self.groq_model = groq_model
        self.similarity_threshold = similarity_threshold

        self.encoder = SentenceTransformer(embedding_model_name)

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")

        self.client = Groq(api_key=api_key)

        self.df = self._load_dataset(csv_path)
        self.documents = self._prepare_documents(self.df)
        self.embeddings = self._build_index(self.documents)

    @staticmethod
    def _load_dataset(path: str) -> pd.DataFrame:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found: {path}")

        df = pd.read_csv(path)

        required = {"question", "answer"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"CSV must contain columns: {', '.join(sorted(required))}. "
                f"Missing: {', '.join(sorted(missing))}"
            )

        df = df.dropna(subset=["question", "answer"]).copy()

        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype(str).str.strip()

        df = df[
            (df["question"] != "") &
            (df["answer"] != "")
        ]

        df = df.drop_duplicates(
            subset=["question", "answer"]
        ).reset_index(drop=True)

        return df

    @staticmethod
    def _prepare_documents(df: pd.DataFrame) -> List[Dict[str, Any]]:
        docs = []

        for row_number, row in df.iterrows():
            question = str(row["question"])
            answer = str(row["answer"])
            category = str(row.get("category", "General"))
            record_id = str(row.get("id", row_number + 1))

            text = (
                f"Category: {category}\n"
                f"Question: {question}\n"
                f"Answer: {answer}"
            )

            docs.append({
                "id": record_id,
                "category": category,
                "question": question,
                "answer": answer,
                "text": text,
            })

        return docs

    def _build_index(self, documents):
        texts = [doc["text"] for doc in documents]

        vectors = self.encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        return vectors

    def retrieve(self, question: str, top_k: int = 3):
        query_vector = self.encoder.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")[0]

        # Cosine similarity using normalized vectors
        scores = np.dot(self.embeddings, query_vector)

        # Get the top matching document indices
        top_indices = np.argsort(scores)[::-1][:min(top_k, len(self.documents))]

        results = []

        for idx in top_indices:
            doc = self.documents[int(idx)].copy()
            doc["score"] = float(scores[idx])
            results.append(doc)

        return results

    def answer(self, question: str, top_k: int = 3):
        if not question or not question.strip():
            return {
                "answer": "Please enter a question.",
                "sources": [],
                "used_llm": False
            }

        sources = self.retrieve(question.strip(), top_k=top_k)

        if not sources or sources[0]["score"] < self.similarity_threshold:
            return {
                "answer": REFUSAL,
                "sources": sources,
                "used_llm": False
            }

        context = "\n\n".join(
            f"[Source {i + 1} | Record ID: {doc['id']} | "
            f"Similarity: {doc['score']:.3f}]\n{doc['text']}"
            for i, doc in enumerate(sources)
        )

        system_prompt = f"""You are a dataset question-answering assistant.
Answer the user's question using ONLY the dataset context provided below.
Do not use outside knowledge, assumptions, or information from memory.
If the context does not contain enough information to answer, reply exactly:
"{REFUSAL}"
Do not invent facts, numbers, policies, dates, or names.
If multiple records are relevant, combine them carefully without adding unsupported details.
Keep the answer concise. You may cite source record IDs such as [Source record 4].

DATASET CONTEXT:
{context}"""

        completion = self.client.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question.strip()},
            ],
            temperature=0,
            max_tokens=350,
        )

        generated = completion.choices[0].message.content or REFUSAL

        return {
            "answer": generated.strip(),
            "sources": sources,
            "used_llm": True
        }
