# The helper that starts test containers
FROM python:3.11-slim

RUN pip install --no-cache-dir fastapi==0.168.3 uvicorn==0.58.0 docker==7.2.0

WORKDIR /sandbox
COPY server.py .

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "9000"]
