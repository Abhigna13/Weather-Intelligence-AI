FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -c "import langgraph; print('LangGraph installed:', langgraph.__file__)"

RUN echo "===== CHECKING REQUIREMENTS =====" \
    && pwd \
    && ls -la \
    && grep -in "langgraph" requirements.txt \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -c "import langgraph; print(langgraph.__file__)"

COPY . .

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
