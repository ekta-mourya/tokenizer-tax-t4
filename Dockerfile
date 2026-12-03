# The scheduling gateway on its own: put it in front of any vLLM OpenAI-compatible server.
FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir aiohttp

COPY tokentax/ tokentax/
COPY gateway.py dashboard.html ./
COPY results/tokenizer_tax.csv results/tokenizer_tax.csv

EXPOSE 9100 9200
ENTRYPOINT ["python", "gateway.py"]
CMD ["--policy", "content-vtc", "--port", "9100", "--public-port", "9200", \
     "--upstream", "http://host.docker.internal:8000"]
