# 🌦️ Weather Intelligence AI

An **AI-powered Weather Intelligence and Climate Decision Support Platform** that combines machine learning, deep learning, time-series forecasting, satellite image analysis, RAG, local LLMs, and AI agents for intelligent weather prediction and research assistance.

---

## 📌 Project Overview

This project is designed to provide an intelligent platform for **weather prediction, climate analysis, and weather-related decision support**.

The system integrates **Machine Learning, Deep Learning, Time-Series Forecasting, Satellite Image Analysis, Explainable AI, Retrieval-Augmented Generation (RAG), Local LLMs, and AI Agents** into a unified weather intelligence platform.

The application provides both **weather prediction capabilities** and an **AI-powered research assistant** for answering weather-related questions using retrieved knowledge.

---

## 🚀 Features

✔️ Weather Data Cleaning & Preprocessing  
✔️ Exploratory Data Analysis (EDA)  
✔️ Advanced Feature Engineering  
✔️ Machine Learning Models  
✔️ Deep Learning Models – LSTM, GRU, CNN-LSTM  
✔️ Time-Series Forecasting – ARIMA, SARIMA, Holt-Winters, Prophet  
✔️ Satellite Image Analysis  
✔️ Random Forest Feature Importance for Explainable AI  
✔️ Model Performance Comparison using MAE, MSE, RMSE & R²  
✔️ FastAPI Prediction Service  
✔️ Streamlit User Interface  
✔️ TF-IDF & FAISS based RAG Pipeline  
✔️ Ollama & Llama 3.2 Local LLM Integration  
✔️ AI-powered Weather Research Assistant  
✔️ AI Agent for Prediction & Knowledge Routing  
✔️ Docker Configuration  

---

## 🛠️ Technologies Used

| Technology | Purpose |
|-----------|--------|
| 🐍 Python | Core programming |
| 🌐 HTML | Web page structure |
| 🎨 CSS | User interface styling |
| ⚡ JavaScript | Frontend functionality |
| 🤖 Scikit-learn | Machine Learning |
| 📈 Linear Regression | Regression model |
| 🌳 Decision Tree | Regression model |
| 🌲 Random Forest | Regression model |
| 🚀 Gradient Boosting | Regression model |
| 🧠 TensorFlow / Keras | Deep Learning |
| 🔄 LSTM / GRU / CNN-LSTM | Weather sequence modelling |
| 📊 ARIMA / SARIMA | Time-Series Forecasting |
| 📉 Holt-Winters / Prophet | Time-Series Forecasting |
| 🔎 TF-IDF | Text retrieval |
| 🗂️ FAISS | Vector similarity search |
| 🦙 Ollama | Local LLM runtime |
| 🤖 Llama 3.2 | Local Language Model |
| 🚀 FastAPI | Prediction API |
| 🎈 Streamlit | Interactive interface |
| 📊 Pandas / NumPy | Data processing |
| 📈 Matplotlib | Data visualization |
| 👁️ OpenCV | Image processing |
| 🐳 Docker | Containerization |
| 🔧 Git / GitHub | Version control |

---

## 📂 Project Structure

```text
Weather-Intelligence-AI/
│
├── api/
│   ├── agent/
│   ├── data/
│   ├── docs/
│   ├── documents/
│   ├── eda/
│   ├── feature_engineering/
│   ├── frontend/
│   ├── genai/
│   ├── mcp/
│   ├── models/
│   ├── notebooks/
│   ├── preprocessing/
│   ├── rag/
│   ├── satellite/
│   ├── vector_store/
│   ├── xai/
│   ├── app.py
│   ├── fastapi_app.py
│   ├── model_loader.py
│   ├── research_assistant.py
│   └── streamlit_app.py
│
├── data/
├── datasets/
├── docs/
├── models/
├── notebooks/
├── reports/
├── satellite/
├── src/
├── ui/
├── Dockerfile
├── .dockerignore
└── requirements.txt
```
---

## 📸 Screenshots

### 🤖 Weather Research Assistant
![Research Assistant](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/research-assistant.png)

### 📊 Analytics Dashboard
![Analytics](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/analytics.png)

### 🧠 Model Performance
![Model Performance](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/model-performance.png)

### 🔮 Weather Prediction
![Prediction History](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/prediction-history.png)

### 🔎 RAG Semantic Search
![RAG Semantic Search](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/rag-semantic-search.png)

### 🌡️ Temperature Prediction
![Temperature Prediction](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/temperature-prediction.png)

### 🌦️ Weather Prediction
![Weather Prediction](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/weather-prediction.png)



---

## 📊 Machine Learning Results

The evaluated Machine Learning models produced the following results:

| Model | MAE | RMSE | R² |
|------|------:|------:|------:|
| Linear Regression | 2.7483 | 3.4357 | 0.8713 |
| Decision Tree | 1.6317 | 2.4930 | 0.9322 |
| Random Forest | 1.2231 | 1.6763 | 0.9694 |
| Gradient Boosting | 2.3307 | 2.9207 | 0.9070 |

The Random Forest model achieved an **R² score of 0.9694 (approximately 96.94%)** among the evaluated Machine Learning models.

---

## 🧠 Deep Learning Models

The project evaluates multiple deep learning architectures for weather-related prediction tasks.

✔️ LSTM  
✔️ GRU  
✔️ CNN-LSTM  

The models are evaluated using:

- MAE
- MSE
- RMSE
- R²

---

## 📈 Time-Series Forecasting

The project includes multiple time-series forecasting approaches:

✔️ ARIMA  
✔️ SARIMA  
✔️ Holt-Winters  
✔️ Prophet  

These models are used for analysing and forecasting weather-related time-series patterns.

---

## 🛰️ Satellite Image Analysis

The platform includes satellite image processing and analysis features such as:

✔️ Grayscale Image Analysis  
✔️ Edge Detection  
✔️ Image Dimensions  
✔️ Channel Information  
✔️ Mean Intensity  
✔️ Intensity Standard Deviation  

---

## 🔍 Explainable AI

The project uses **Random Forest tree-based feature importance** to understand the contribution of input features to model predictions.

Feature importance outputs are stored under:

```text
reports/xai/
```

---

## 🤖 RAG Weather Research Assistant

The platform integrates Retrieval-Augmented Generation (RAG) with semantic knowledge retrieval to answer weather-related research questions.

### RAG Architecture

```text
Weather Knowledge Base
        ↓
Text Chunking
        ↓
TF-IDF / Semantic Retrieval
        ↓
FAISS Vector Store
        ↓
Relevant Context Retrieval
        ↓
LLM Response Generation
        ↓
Weather Research Answer with Sources
```

### LLM Integrations

- **Groq:** Used by the LangChain-based RAG workflow.
- **Llama 3.2 3B via Ollama:** Integrated in the Streamlit weather research assistant.

The system retrieves relevant knowledge before generating research responses.

---

## 🧩 AI Agent

The AI Agent routes user queries between the **weather prediction system** and the **RAG knowledge assistant**.

### 🔮 Prediction Route

```text
User Query
    ↓
AI Agent
    ↓
Weather Prediction System
    ↓
Trained ML Model
    ↓
Predicted Weather Result
    ↓
Response to User
```

### 📚 Knowledge Route

```text
User Query
    ↓
AI Agent
    ↓
RAG Knowledge Base
    ↓
FAISS Retrieval
    ↓
Relevant Context
    ↓
Response Generation# 🌦️ Weather Intelligence AI

An **AI-powered Weather Intelligence and Climate Decision Support Platform** that combines machine learning, deep learning, time-series forecasting, satellite image analysis, RAG, local LLMs, and AI agents for intelligent weather prediction and research assistance.

---

## 📌 Project Overview

This project is designed to provide an intelligent platform for **weather prediction, climate analysis, and weather-related decision support**.

The system integrates **Machine Learning, Deep Learning, Time-Series Forecasting, Satellite Image Analysis, Explainable AI, Retrieval-Augmented Generation (RAG), Local LLMs, and AI Agents** into a unified weather intelligence platform.

The application provides both **weather prediction capabilities** and an **AI-powered research assistant** for answering weather-related questions using retrieved knowledge.

---

## 🚀 Features

✔️ Weather Data Cleaning & Preprocessing  
✔️ Exploratory Data Analysis (EDA)  
✔️ Advanced Feature Engineering  
✔️ Machine Learning Models  
✔️ Deep Learning Models – LSTM, GRU, CNN-LSTM  
✔️ Time-Series Forecasting – ARIMA, SARIMA, Holt-Winters, Prophet  
✔️ Satellite Image Analysis  
✔️ Random Forest Feature Importance for Explainable AI  
✔️ Model Performance Comparison using MAE, MSE, RMSE & R²  
✔️ FastAPI Prediction Service  
✔️ Streamlit User Interface  
✔️ TF-IDF & FAISS based RAG Pipeline  
✔️ Ollama & Llama 3.2 Local LLM Integration  
✔️ AI-powered Weather Research Assistant  
✔️ AI Agent for Prediction & Knowledge Routing  
✔️ Docker Configuration  

---

## 🛠️ Technologies Used

| Technology | Purpose |
|-----------|--------|
| 🐍 Python | Core programming |
| 🌐 HTML | Web page structure |
| 🎨 CSS | User interface styling |
| ⚡ JavaScript | Frontend functionality |
| 🤖 Scikit-learn | Machine Learning |
| 📈 Linear Regression | Regression model |
| 🌳 Decision Tree | Regression model |
| 🌲 Random Forest | Regression model |
| 🚀 Gradient Boosting | Regression model |
| 🧠 TensorFlow / Keras | Deep Learning |
| 🔄 LSTM / GRU / CNN-LSTM | Weather sequence modelling |
| 📊 ARIMA / SARIMA | Time-Series Forecasting |
| 📉 Holt-Winters / Prophet | Time-Series Forecasting |
| 🔎 TF-IDF | Text retrieval |
| 🗂️ FAISS | Vector similarity search |
| 🦙 Ollama | Local LLM runtime |
| 🤖 Llama 3.2 | Local Language Model |
| 🚀 FastAPI | Prediction API |
| 🎈 Streamlit | Interactive interface |
| 📊 Pandas / NumPy | Data processing |
| 📈 Matplotlib | Data visualization |
| 👁️ OpenCV | Image processing |
| 🐳 Docker | Containerization |
| 🔧 Git / GitHub | Version control |

---

## 📂 Project Structure

```text
Weather-Intelligence-AI/
│
├── api/
│   ├── agent/
│   ├── data/
│   ├── docs/
│   ├── documents/
│   ├── eda/
│   ├── feature_engineering/
│   ├── frontend/
│   ├── genai/
│   ├── mcp/
│   ├── models/
│   ├── notebooks/
│   ├── preprocessing/
│   ├── rag/
│   ├── satellite/
│   ├── vector_store/
│   ├── xai/
│   ├── app.py
│   ├── fastapi_app.py
│   ├── model_loader.py
│   ├── research_assistant.py
│   └── streamlit_app.py
│
├── data/
├── datasets/
├── docs/
├── models/
├── notebooks/
├── reports/
├── satellite/
├── src/
├── ui/
├── Dockerfile
├── .dockerignore
└── requirements.txt
```
---

## 📸 Screenshots

### 🤖 Weather Research Assistant
![Research Assistant](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/research-assistant.png)

### 📊 Analytics Dashboard
![Analytics](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/analytics.png)

### 🧠 Model Performance
![Model Performance](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/model-performance.png)

### 🔮 Weather Prediction
![Prediction History](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/prediction-history.png)

### 🔎 RAG Semantic Search
![RAG Semantic Search](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/rag-semantic-search.png)

### 🌡️ Temperature Prediction
![Temperature Prediction](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/temperature-prediction.png)

### 🌦️ Weather Prediction
![Weather Prediction](https://github.com/Abhigna13/Weather-Intelligence-AI/blob/main/api/agent/screenshots/weather-prediction.png)



---

## 📊 Machine Learning Results

The evaluated Machine Learning models produced the following results:

| Model | MAE | RMSE | R² |
|------|------:|------:|------:|
| Linear Regression | 2.7483 | 3.4357 | 0.8713 |
| Decision Tree | 1.6317 | 2.4930 | 0.9322 |
| Random Forest | 1.2231 | 1.6763 | 0.9694 |
| Gradient Boosting | 2.3307 | 2.9207 | 0.9070 |

The Random Forest model achieved an **R² score of 0.9694 (approximately 96.94%)** among the evaluated Machine Learning models.

---

## 🧠 Deep Learning Models

The project evaluates multiple deep learning architectures for weather-related prediction tasks.

✔️ LSTM  
✔️ GRU  
✔️ CNN-LSTM  

The models are evaluated using:

- MAE
- MSE
- RMSE
- R²

---

## 📈 Time-Series Forecasting

The project includes multiple time-series forecasting approaches:

✔️ ARIMA  
✔️ SARIMA  
✔️ Holt-Winters  
✔️ Prophet  

These models are used for analysing and forecasting weather-related time-series patterns.

---

## 🛰️ Satellite Image Analysis

The platform includes satellite image processing and analysis features such as:

✔️ Grayscale Image Analysis  
✔️ Edge Detection  
✔️ Image Dimensions  
✔️ Channel Information  
✔️ Mean Intensity  
✔️ Intensity Standard Deviation  

---

## 🔍 Explainable AI

The project uses **Random Forest tree-based feature importance** to understand the contribution of input features to model predictions.

Feature importance outputs are stored under:

```text
reports/xai/
```

---

## 🤖 RAG Weather Research Assistant

The platform integrates Retrieval-Augmented Generation (RAG) with semantic knowledge retrieval to answer weather-related research questions.

### RAG Architecture

```text
Weather Knowledge Base
        ↓
Text Chunking
        ↓
TF-IDF / Semantic Retrieval
        ↓
FAISS Vector Store
        ↓
Relevant Context Retrieval
        ↓
LLM Response Generation
        ↓
Weather Research Answer with Sources
```

### LLM Integrations

- **Groq:** Used by the LangChain-based RAG workflow.
- **Llama 3.2 3B via Ollama:** Integrated in the Streamlit weather research assistant.

The system retrieves relevant knowledge before generating research responses.

---

## 🧩 AI Agent

The AI Agent routes user queries between the **weather prediction system** and the **RAG knowledge assistant**.

### 🔮 Prediction Route

```text
User Query
    ↓
AI Agent
    ↓
Weather Prediction System
    ↓
Trained ML Model
    ↓
Predicted Weather Result
    ↓
Response to User
```

### 📚 Knowledge Route

```text
User Query
    ↓
AI Agent
    ↓
RAG Knowledge Base
    ↓
FAISS Retrieval
    ↓
Relevant Context
    ↓
Response Generation
    ↓
Generated Answer
```

---

## 🚀 FastAPI Endpoints

The application provides REST API endpoints for weather prediction, model information, analytics, and AI-powered research assistance.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| GET | `/model-info` | Model information |
| GET | `/model-performance` | Model performance metrics |
| GET | `/analytics-data` | Weather analytics data |
| GET | `/prediction-history` | Prediction history |
| POST | `/predict` | Weather temperature prediction |
| POST | `/research` | Weather research assistant |
| POST | `/research-langchain` | LangChain-based RAG research |
| POST | `/research-langgraph` | LangGraph research workflow |
| POST | `/research-full` | Full weather research workflow |
| POST | `/analytical-weather` | Analytical weather workflow |

### Web Application Routes

| Endpoint | Purpose |
|---|---|
| `/app` | Weather dashboard |
| `/analytics` | Analytics dashboard |
| `/model-performance-page` | Model performance page |
| `/prediction-history-page` | Prediction history page |
| `/research-assistant` | Weather research assistant |

---

## 🌐 Web Application

The Weather Intelligence AI platform uses FastAPI to serve its web interface and backend services.

- **Frontend:** HTML, CSS, JavaScript
- **Backend:** FastAPI
- **Static Files:** Served from `api/frontend/`
- **Frontend Mount:** `/frontend`

### Application Pages

| Page | URL |
|---|---|
| Weather Dashboard | `/app` |
| Analytics Dashboard | `/analytics` |
| Model Performance | `/model-performance-page` |
| Prediction History | `/prediction-history-page` |
| Weather Research Assistant | `/research-assistant` |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/Abhigna13/Weather-Intelligence-AI.git
cd Weather-Intelligence-AI
```

### 2. Create and Activate Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Start the Main FastAPI Application

```powershell
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

- Dashboard: http://127.0.0.1:8000/app
- API Documentation: http://127.0.0.1:8000/docs
- Research Assistant: http://127.0.0.1:8000/research-assistant

### 5. Start the Separate Prediction API

Open another terminal:

```powershell
.\venv\Scripts\Activate.ps1
python -m uvicorn api.fastapi_app:app --host 127.0.0.1 --port 8001
```

### 6. Start the Streamlit Prediction Interface

Open a third terminal:

```powershell
.\venv\Scripts\Activate.ps1
python -m streamlit run api/streamlit_app.py
```

Open: http://localhost:8501

### 7. Optional Standalone Components

Weather AI Agent:

```powershell
python api/agent/weather_agent.py
```

RAG Assistant:

```powershell
python api/rag/rag_assistant.py
```

---

## 🐳 Docker

The project also includes Docker configuration for containerized deployment.

### Build Docker Image

```powershell
docker build -t weather-intelligence-ai .
```

### Run Docker Container

```powershell
docker run -p 8000:8000 weather-intelligence-ai
```

---

## 🎓 Internship Project

**MacroEdtech GenAI Research Internship**

This project was developed as part of the **GenAI Research Internship**, focusing on the integration of Artificial Intelligence, Machine Learning, Generative AI, RAG, and intelligent decision-support systems for weather and climate applications.

---

## 🔮 Future Enhancements

✔️ Transformer-based Embeddings  
✔️ Advanced Satellite Image Classification  
✔️ Advanced Weather Forecasting  
✔️ SHAP / LIME Explainability  
✔️ MCP Integration  
✔️ Advanced AI Agent Workflows  
✔️ Cloud Deployment  
✔️ Real-Time Weather API Integration  

---

## 👩‍💻 Author

**Abhigna**

Artificial Intelligence & Data Science Student  
Weather Intelligence AI Project

---

## ⭐ Support

If you found this project helpful, consider giving it a **⭐ on GitHub**.

    ↓
Generated Answer
```

---

## 🚀 FastAPI Endpoints

The application provides REST API endpoints for weather prediction, model information, analytics, and AI-powered research assistance.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| GET | `/model-info` | Model information |
| GET | `/model-performance` | Model performance metrics |
| GET | `/analytics-data` | Weather analytics data |
| GET | `/prediction-history` | Prediction history |
| POST | `/predict` | Weather temperature prediction |
| POST | `/research` | Weather research assistant |
| POST | `/research-langchain` | LangChain-based RAG research |
| POST | `/research-langgraph` | LangGraph research workflow |
| POST | `/research-full` | Full weather research workflow |
| POST | `/analytical-weather` | Analytical weather workflow |

### Web Application Routes

| Endpoint | Purpose |
|---|---|
| `/app` | Weather dashboard |
| `/analytics` | Analytics dashboard |
| `/model-performance-page` | Model performance page |
| `/prediction-history-page` | Prediction history page |
| `/research-assistant` | Weather research assistant |

---

## 🌐 Web Application

The Weather Intelligence AI platform uses FastAPI to serve its web interface and backend services.

- **Frontend:** HTML, CSS, JavaScript
- **Backend:** FastAPI
- **Static Files:** Served from `api/frontend/`
- **Frontend Mount:** `/frontend`

### Application Pages

| Page | URL |
|---|---|
| Weather Dashboard | `/app` |
| Analytics Dashboard | `/analytics` |
| Model Performance | `/model-performance-page` |
| Prediction History | `/prediction-history-page` |
| Weather Research Assistant | `/research-assistant` |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/Abhigna13/Weather-Intelligence-AI.git
cd Weather-Intelligence-AI
```

### 2. Create and Activate Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Start the Main FastAPI Application

```powershell
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

- Dashboard: http://127.0.0.1:8000/app
- API Documentation: http://127.0.0.1:8000/docs
- Research Assistant: http://127.0.0.1:8000/research-assistant

### 5. Start the Separate Prediction API

Open another terminal:

```powershell
.\venv\Scripts\Activate.ps1
python -m uvicorn api.fastapi_app:app --host 127.0.0.1 --port 8001
```

### 6. Start the Streamlit Prediction Interface

Open a third terminal:

```powershell
.\venv\Scripts\Activate.ps1
python -m streamlit run api/streamlit_app.py
```

Open: http://localhost:8501

### 7. Optional Standalone Components

Weather AI Agent:

```powershell
python api/agent/weather_agent.py
```

RAG Assistant:

```powershell
python api/rag/rag_assistant.py
```

---

## 🐳 Docker

The project also includes Docker configuration for containerized deployment.

### Build Docker Image

```powershell
docker build -t weather-intelligence-ai .
```

### Run Docker Container

```powershell
docker run -p 8000:8000 weather-intelligence-ai
```

---

## 🎓 Internship Project

**MacroEdtech GenAI Research Internship**

This project was developed as part of the **GenAI Research Internship**, focusing on the integration of Artificial Intelligence, Machine Learning, Generative AI, RAG, and intelligent decision-support systems for weather and climate applications.

---

## 🔮 Future Enhancements

✔️ Transformer-based Embeddings  
✔️ Advanced Satellite Image Classification  
✔️ Advanced Weather Forecasting  
✔️ SHAP / LIME Explainability  
✔️ MCP Integration  
✔️ Advanced AI Agent Workflows  
✔️ Cloud Deployment  
✔️ Real-Time Weather API Integration  

---

## 👩‍💻 Author

**Abhigna**

Artificial Intelligence & Data Science Student  
Weather Intelligence AI Project

---

## ⭐ Support

If you found this project helpful, consider giving it a **⭐ on GitHub**.
