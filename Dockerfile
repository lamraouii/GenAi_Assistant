# One image for the API and the interface: docker-compose.yml chooses which one to start.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# Installed before copying the code, so a code change does not reinstall everything.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit .streamlit
COPY app app
COPY ui ui

RUN useradd --create-home appuser && mkdir -p data/docs && chown -R appuser data
USER appuser

CMD ["python", "-m", "app.api"]
