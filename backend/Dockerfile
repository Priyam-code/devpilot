# Built from the top folder of the project: docker build -f backend/Dockerfile .

# Small Linux image with Python 3.11
FROM python:3.11-slim

# git, for cloning repos (ca-certificates lets it verify https sites)
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Later commands run in this folder
WORKDIR /app

# Dependencies first, so Docker reuses this step when only the code changes
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The app and the MCP servers it starts
COPY backend/app ./app
COPY mcp-servers /mcp-servers

# Where Python looks for our code
ENV PYTHONPATH=/app:/mcp-servers

# Start the web server when the container starts. A host such as Render chooses the
# port and puts it in PORT. Without it, the port is 8000. "exec" lets the server hear
# when the host wants it to stop.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
