# Specter - Backend 🐍

**The Core API and AI Orchestration Engine for the Specter Legal AI Assistant.**

[![Language: Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Framework: FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Platform: Google Cloud](https://img.shields.io/badge/Google_Cloud-4285F4?style=for-the-badge&logo=google-cloud&logoColor=white)](https://cloud.google.com/)

---

## 📋 Overview

This repository contains the backend service for Specter, a generative AI application built for the Google Cloud Gen AI Exchange Hackathon. This service is responsible for all core logic, including document processing, AI analysis, data storage, and providing a RESTful API for the frontend client.

It's a robust **FastAPI** application designed to be deployed as a serverless container on **Google Cloud Run**.

---

## ⚙️ Architecture & Process Flow

The backend orchestrates a multi-step pipeline using various Google Cloud services to analyze legal documents.

1.  **File Ingestion**: Receives multipart file uploads from the frontend. The files are immediately pushed to a secure bucket in **Google Cloud Storage**.
2.  **Document Intelligence**: The stored document is processed by **Google Document AI** to perform OCR and layout parsing. This extracts not only the raw text but also the precise bounding box coordinates for every paragraph.
3.  **AI Summarization**: The extracted text is then passed to **Gemini 1.5**. The model, using structured output, analyzes the text and generates a detailed JSON object containing a comprehensive summary, identified financial terms, key dates, obligations, and a full risk assessment.
4.  **Data Persistence**: The generated JSON summary is stored in **Firestore** under the user's conversation history for quick retrieval and display on the frontend.
5.  **Vectorization for RAG**: For the "Chat with your Doc" feature, the document text is chunked, converted into vector embeddings, and stored in **BigQuery Vector Search**. This enables semantic search capabilities.
6.  **API Endpoints**: The entire workflow is exposed through a series of RESTful API endpoints that the frontend consumes.

---

## 🔌 API Endpoints

The following are the primary endpoints exposed by the FastAPI application.

### Core Workflow
* `POST /upload_files`: Uploads files to Google Cloud Storage.
* `POST /process_documents`: Sends uploaded files to Document AI for text extraction.
* `POST /create_summary`: Generates the structured summary using Gemini.
* `POST /save_summary`: Saves the final summary to Firestore.
* `POST /process_complete_workflow`: A single endpoint that executes the entire pipeline from upload to saving the summary.

### Conversational AI
* `POST /llmcall`: A generic endpoint to interact with the Gemini model. This powers the conversational chat feature, leveraging the RAG pipeline with BigQuery.

### Data Retrieval
* `POST /get_conversation_ids`: Retrieves a list of all conversation IDs for a given user.
* `POST /get_conversation`: Fetches the detailed analysis and summary for a specific conversation.
* `POST /get_files`: Retrieves the base64-encoded original documents for a conversation from Cloud Storage.

---

## 🛠️ Technology Stack

* **API Framework**: FastAPI
* **AI Orchestration**: LangChain, LangGraph
* **Google Cloud Services**:
    * **Compute**: Cloud Run
    * **AI/ML**: Gemini 1.5, Document AI, Text Embedding Models
    * **Storage**: Cloud Storage, Firestore, BigQuery (Vector Search)
* **Programming Language**: Python

---

## 🚀 Local Development Setup

Follow these steps to run the backend service on your local machine.

### Prerequisites
* Python 3.9+
* Google Cloud SDK installed and configured

### Installation

1.  **Clone the repository**:
    ```bash
    git clone [https://github.com/19Doors/Specter-backend.git](https://github.com/19Doors/Specter-backend.git)
    cd Specter-backend
    ```

2.  **Create and activate a virtual environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install the required dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up environment variables**:
    Create a `.env` file in the root of the project and add your Google API Key. This is used for authenticating with Google's Generative AI services.
    ```env
    GOOGLE_API_KEY="your_google_api_key_here"
    ```

5.  **Authenticate with Google Cloud**:
    Log in with a user account that has access to the required GCP services (Document AI, Firestore, etc.).
    ```bash
    gcloud auth application-default login
    ```

### Running the Server

Once the setup is complete, you can start the development server using Uvicorn.

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
