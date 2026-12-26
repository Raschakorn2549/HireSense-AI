FROM python:3.12-slim
ENV PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY docker/requirements-api.txt .
RUN pip install --no-cache-dir --only-binary=:all: --no-deps -r requirements-api.txt && pip check
COPY dataset/taxonomy/ dataset/taxonomy/
COPY db/ db/
COPY hiresense/ hiresense/
COPY tools/seed.py tools/
# The models' answers are kept in cache/ (a volume of its own, never this machine's cache/ folder).
RUN useradd --no-create-home app && mkdir cache && chown app cache
USER app
EXPOSE 8000
CMD ["uvicorn", "hiresense.api.app:main", "--factory", "--host", "0.0.0.0", "--port", "8000"]
