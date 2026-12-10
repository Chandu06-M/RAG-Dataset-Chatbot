# RAG-Based Dataset Chatbot

## Project Overview
The RAG-Based Dataset Chatbot is a question-answering application that uses Retrieval-Augmented Generation (RAG) to provide answers based on information stored in a structured dataset.

It retrieves relevant information from a CSV dataset using semantic similarity and uses a Large Language Model (LLM) to generate context-based responses.

## Features
- Loads information from a CSV dataset using Pandas.
- Converts text into vector embeddings using Sentence Transformers.
- Retrieves relevant information using similarity search.
- Generates answers using the Groq LLM API.
- Provides a chatbot interface using Streamlit.
- Uses retrieved context to generate relevant answers.

## Technologies Used
- Python
- Pandas
- Sentence Transformers
- NumPy
- Groq API
- Streamlit

## Project Structure

```text
RAG_Dataset_Chatbot/
│
├── data/
│   └── college_faq.csv
│
├── app.py
├── rag_pipeline.py
├── requirements.txt
├── README.md
├── test_report.md
└── .env.example
```

## Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd RAG_Dataset_Chatbot
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

5. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

6. Configure your Groq API key in a `.env` file.

## Run the Application

```bash
python -m streamlit run app.py
```

## Working Process

1. Dataset Loading
2. Text Processing
3. Embedding Generation
4. Similarity-Based Retrieval
5. Context Preparation
6. LLM-Based Answer Generation
7. Displaying Responses Through Streamlit

## Project Status

Source code and project setup are available. Local execution and testing are currently in progress.

## Author
Meka Chandu
2300032272
B.Tech – Computer Science and Engineering