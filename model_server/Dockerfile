FROM python:3.12-slim
WORKDIR /srv
ARG MODEL_MODE=stub
COPY requirements.txt requirements-hf.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$MODEL_MODE" = "hf" ]; then pip install --no-cache-dir -r requirements-hf.txt; fi
COPY app ./app
ENV MODEL_MODE=${MODEL_MODE}
EXPOSE 9000
HEALTHCHECK --interval=5s --timeout=3s --retries=20 CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:9000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9000", "--timeout-keep-alive", "75", "--log-level", "warning"]
