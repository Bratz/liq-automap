# The only container artefact in the repo: the API for the OCI target. Local development never uses it.
# Build from the repo root:  docker build -f api/Dockerfile -t liq-api .
# Python 3.10 — the line the code was tested on (3.10.11 locally).

FROM python:3.10-slim AS deps
WORKDIR /build
COPY api/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LIQ_TARGET_DIR=/app/target \
    LIQ_MODEL_DIR=/app/model
WORKDIR /app
COPY --from=deps /install /usr/local
COPY automap.py article_model.py charcnn.py codemap.py copybook.py demo_schema.py documents.py db.py describe.py joins.py memory.py names.py planner.py rules.py sqlgen.py structure.py weights.py weights.json glossary.csv ./
# what Admin > Weights scores a set on (bench.py --weights-check): the BaNCS tables and CUSTMAST with its truth
COPY bench.py ./
COPY bench/bancs ./bench/bancs
COPY bench/custmast.json ./bench/custmast.json
COPY samples/vsam ./samples/vsam
COPY targets ./targets
COPY dictionaries ./dictionaries
COPY api/main.py api/main.py
# never in the image: web/ (Vercel), tests, .env, target data
# (target data is mounted at /app/target by the compose file; without it the synthetic demo schema is used)
# the trained model is written here (a named volume in the compose file, so it survives rebuilds)
RUN useradd --create-home --uid 10001 app && mkdir model && chown app model
USER app
EXPOSE 8070
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8070", "--proxy-headers", "--forwarded-allow-ips", "*"]
