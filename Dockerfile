FROM python:3.13-slim
WORKDIR /lab
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py report.json scifact-report.json ./
EXPOSE 8501 8000
CMD ["streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--server.headless=true"]

COPY .streamlit/config.toml .streamlit/config.toml
