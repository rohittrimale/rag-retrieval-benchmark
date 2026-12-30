FROM python:3.13-slim
WORKDIR /lab
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt models.py ./
RUN pip install --no-cache-dir torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt sentence-transformers==6.3.0 transformers==5.27.1 \
 && pip check && python models.py
COPY *.py report.json scifact-report.json ./
COPY .streamlit/config.toml .streamlit/config.toml
RUN useradd --create-home --uid 1000 labuser
USER labuser
ENV VECTORLAB_SAMPLE_ONLY=1 HF_HUB_OFFLINE=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8501 8000
CMD ["streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--server.headless=true"]

