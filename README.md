# AI Engineering Assistant (RAG Agent)

A Retrieval-Augmented Generation (RAG) AI agent designed to assist embedded engineers. This tool parses technical datasheets (PDFs), retrieves specific component specifications, and performs engineering calculations (e.g., LED resistors, battery life estimation) using a Python-based LLM agent.

## 🚀 Features

* **Semantic Search:** Uses Vector Embeddings (FAISS) to understand and retrieve technical data from PDF manuals.
* **Engineering Tools:**
    * **Datasheet Search:** Instantly finds voltage, current, and pinout specs.
    * **Resistor Calculator:** Calculates precise series resistance for LED circuits.
    * **Battery Estimator:** Estimates IoT device uptime based on active/sleep current duty cycles.
* **Intelligent Agent:** Uses Google Gemini (via LangChain) to reason through queries, selecting the right tool for the job.

## 🛠️ Tech Stack

* **Python**
* **LangChain** (Orchestration)
* **Google Gemini** (LLM)
* **FAISS** (Vector Database)
* **HuggingFace** (Embeddings)

## ⚙️ How to Run Locally

1.  **Clone the repo:**
    ```bash
    git clone [https://github.com/sachint19004/AI-Engineering-Assistant.git](https://github.com/sachint19004/AI-Engineering-Assistant.git)
    cd AI-Engineering-Assistant
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up keys:**
    * Create a `.env` file in the root folder.
    * Add your API key: `GOOGLE_API_KEY=your_key_here`

4.  **Build the Brain (Ingest Data):**
    * Place your technical PDFs in the `data/` folder.
    * Run the ingestion script to create the vector database:
    ```bash
    python ingest.py
    ```

5.  **Run the Agent:**
    ```bash
    # Run in terminal chat mode
    python agent.py
    
    # OR run with Google ADK Web UI (if installed)
    adk web .
    ```

## 📂 Project Structure

* `agent.py`: Main application logic and tool definitions.
* `ingest.py`: Script to split PDFs and generate FAISS embeddings.
* `data/`: Directory for storing PDF manuals.
