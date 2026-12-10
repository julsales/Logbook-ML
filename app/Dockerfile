FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY metrics.py servicos.py glossario.py app.py ./
COPY .streamlit ./.streamlit
COPY sample ./sample

# A pasta data/ do repositório é montada em /data (só leitura) pelo docker-compose.
ENV DATA_ROOT=/data
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
