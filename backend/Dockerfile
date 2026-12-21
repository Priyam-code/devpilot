# Small Linux image with Python 3.11
FROM python:3.11-slim

# git, for cloning repos (ca-certificates lets it verify https sites)
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Later commands run in this folder
WORKDIR /app

# Dependencies first, so Docker reuses this step when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The backend code
COPY . .

# Start the web server when the container starts
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
