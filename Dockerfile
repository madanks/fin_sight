# FinSight as one container: the Streamlit app, which also starts the MCP server as a child
# process. Keys are NOT baked in: pass them as environment variables (see docs/deploy.md).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/app \
    FINSIGHT_DATA_DIR=/data \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# A non-root user, and a data folder it owns (mount a volume here to keep profiles and goals).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data \
    && chown -R app:app /app /data /home/app
WORKDIR /app
USER app

# The app checks that it runs from <project>/.venv, so the dependencies go there.
COPY --chown=app:app requirements.txt .
RUN python -m venv .venv && .venv/bin/pip install -r requirements.txt

COPY --chown=app:app config.yaml ./
COPY --chown=app:app .streamlit ./.streamlit
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app src ./src

VOLUME ["/data"]
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD .venv/bin/python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"

CMD [".venv/bin/python", "-m", "streamlit", "run", "src/web_app/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501"]
