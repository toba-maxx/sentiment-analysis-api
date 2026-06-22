# 🔮 Sentiment Analysis Service

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white&style=flat-square)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-v0.110%2B-009688?logo=fastapi&logoColor=white&style=flat-square)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-v2.2%2B-EE4C2C?logo=pytorch&logoColor=white&style=flat-square)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Transformers-yellow?style=flat-square)](https://huggingface.co/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-v1.4%2B-F7931E?logo=scikit-learn&logoColor=white&style=flat-square)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Supported-2496ED?logo=docker&logoColor=white&style=flat-square)](https://www.docker.com/)

A production-ready Natural Language Processing (NLP) microservice engineered to classify social media content into three distinct sentiment categories: **Negative**, **Neutral**, and **Positive**. This repository represents a complete machine learning lifecycle, showcasing raw data preprocessing, model selection and evaluation, containerization, and RESTful API serving.

---

## 🚀 Key Features

* **Dual-Model Support**: Switch seamlessly between a lightweight baseline model and a state-of-the-art deep learning model.
* **FastAPI Backend**: Asynchronous, high-performance API supporting both single and batch predictions.
* **Docker Containerized**: Out-of-the-box support for containerized deployment using Docker and Docker Compose.
* **Rigorous Validation**: Integrated unit and integration testing suite covering the processing pipeline and API handlers.

---

## 📊 Model Architecture & Benchmarks

The service implements two distinct modeling paradigms, balancing computational latency with predictive accuracy:

1. **Baseline Model (Logistic Regression)**
   * **Pipeline**: Text preprocessing followed by Sublinear TF-IDF vectorization (unigrams & bigrams) and an L-BFGS optimized Logistic Regression classifier.
   * **Best For**: High-throughput environments, low-latency constraints, and CPU-only architectures.
2. **Advanced Model (DistilBERT)**
   * **Pipeline**: A fine-tuned `distilbert-base-uncased` transformer using Hugging Face's trainer and tokenization interfaces.
   * **Best For**: Capturing complex semantic context, sarcasm, and slang typical of social media text.

### Performance Summary

Evaluation metrics measured on the `tweet_eval` (sentiment) test suite:

| Metric | 📈 Baseline (Logistic Regression) | 🧠 Advanced (DistilBERT) |
| :--- | :---: | :---: |
| **Accuracy** | `58.50%` | **`69.31%`** |
| **Weighted F1-Score** | `0.5759` | **`0.6913`** |
| **Inference Latency (CPU)** | **`< 5 ms`** | `~50 ms` |
| **Artifact Size** | **`~15 MB`** | `~268 MB` |
| **Primary Advantage** | Zero-dependency, lightweight, ultra-fast | High accuracy, semantic context |

---

## 📁 Repository Structure

```text
.
├── .github/workflows/   # CI/CD workflows
├── models/              # Local directory for saving trained artifacts
├── src/                 # Main application source code
│   ├── api/             # FastAPI deployment layer
│   │   ├── main.py      # App definition & lifespan management
│   │   ├── predictors.py# Inference abstractions (SKLearn & Transformers)
│   │   └── schemas.py   # Pydantic models for request/response validation
│   └── training/        # Model training & ingestion pipelines
│       ├── data/        # Data assets
│       ├── data_processing.py
│       ├── load_data.py
│       ├── train.py     # Baseline training script
│       └── train_advanced.py # DistilBERT training script
├── tests/               # Pytest suite for API and logic
├── Dockerfile           # Multi-stage Docker build
├── docker-compose.yml   # Orchestration and runtime configurations
└── requirements.txt     # Python package dependencies
```

---

## 🛠️ Setup & Local Installation

### Prerequisites
* **Python 3.12+**
* **Docker & Docker Compose** (Optional, for containerized runner)

### Step 1: Virtual Environment Setup
Clone the repository, initialize a virtual environment, and install dependencies:
```bash
# Create the virtual environment
python -m venv venv

# Activate the virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows (Command Prompt):
venv\Scripts\activate.bat
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

---

## 🏋️ Model Training

Run training scripts to populate the `models/` directory before starting the API server.

### 1. Train the Baseline Model
```bash
python src/training/train.py
```

### 2. Train the Advanced Transformer Model
```bash
python src/training/train_advanced.py
```
> [!NOTE]  
> The advanced model training script will automatically download the base weights, process datasets, fine-tune the model, and output the checkpoints to the `models/distilbert_sentiment` path.

---

## 🖥️ Running the API

### Option A: Local Execution
The server reads the `MODEL_TYPE` environment variable to decide which model to serve.

#### Using the Advanced Model (Default)
```bash
# On macOS/Linux:
export MODEL_TYPE=advanced
# On Windows (PowerShell):
$env:MODEL_TYPE="advanced"

python -m uvicorn src.api.main:app --reload
```

#### Using the Baseline Model
```bash
# On macOS/Linux:
export MODEL_TYPE=baseline
# On Windows (PowerShell):
$env:MODEL_TYPE="baseline"

python -m uvicorn src.api.main:app --reload
```

### Option B: Running with Docker Compose
To build and run the containerized app instantly:
```bash
docker compose up --build
```
The API becomes available at **`http://localhost:8000`**.

---

## 📡 API Endpoints & Usage

Once the server is running, the interactive documentation is accessible at `http://localhost:8000/docs`.

### 1. Health Status (`GET /health`)
Verifies API status and confirms which model is currently loaded.
```bash
curl -X GET http://localhost:8000/health
```
**Response Sample**:
```json
{
  "status": "healthy",
  "model_version": "advanced"
}
```

### 2. Single Sentiment Prediction (`POST /predict`)
Classifies the sentiment of a single piece of text.
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I really enjoyed this movie! The plot was incredible."}'
```
**Response Sample**:
```json
{
  "text": "I really enjoyed this movie! The plot was incredible.",
  "label": "positive",
  "confidence": 0.9854
}
```

### 3. Batch Predictions (`POST /predict/batch`)
Classifies multiple inputs in parallel for higher efficiency.
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["The service was great.", "I am very disappointed with the product."]}'
```
**Response Sample**:
```json
{
  "predictions": [
    {
      "text": "The service was great.",
      "label": "positive",
      "confidence": 0.9652
    },
    {
      "text": "I am very disappointed with the product.",
      "label": "negative",
      "confidence": 0.9918
    }
  ]
}
```

---

## 🧪 Testing

The pytest suite verifies dataset processing pipelines and API controllers:
```bash
python -m pytest
```
