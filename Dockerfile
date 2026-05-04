FROM python:3.10-slim

WORKDIR /app
COPY pyproject.toml requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY . .
ENV PYTHONPATH=/app/src
CMD ["pytest", "-q"]
