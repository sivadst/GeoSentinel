FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and artifacts
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY configs/ configs/
COPY data/ data/
COPY models/ models/

# Expose ports for FastAPI and Streamlit
EXPOSE 8000
EXPOSE 8501

# Add startup script
COPY <<-"SH" /app/start.sh
#!/bin/bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 &
streamlit run app/Home.py --server.port 8501 --server.address 0.0.0.0
SH
RUN chmod +x /app/start.sh

CMD ["/app/start.sh"]
