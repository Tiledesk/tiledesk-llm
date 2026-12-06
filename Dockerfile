# --- STAGE 1: Builder (Python) ---
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS python-builder

ARG EXTRAS='all'
WORKDIR /build

# Compilatore C solo nel builder: alcune dipendenze non hanno wheel per Python 3.13
# (mmh3 4.x, fissato da pinecone-text) e si compilano dai sorgenti
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# Dipendenze dalle versioni di uv.lock (le stesse dei test), con gli hash: senza il lock
# ogni build prendeva l'ultima release compatibile (es. Playwright 1.65 senza libatomic1).
# Il layer resta in cache finché pyproject.toml e uv.lock non cambiano.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-emit-project ${EXTRAS:+--extra "$EXTRAS"} -o requirements.txt \
    && uv pip install --system --no-cache -r requirements.txt

# Il pacchetto tilellm, senza risolvere di nuovo le dipendenze
COPY ./tilellm ./tilellm
RUN uv pip install --system --no-cache --no-deps .

# --- STAGE 2: Builder (Node.js) ---
FROM node:16-slim AS node-builder
WORKDIR /usr/src/app
COPY worker/package*.json ./
ARG NPM_TOKEN
RUN if [ "$NPM_TOKEN" ]; then echo "//registry.npmjs.org/:_authToken=$NPM_TOKEN" > .npmrc; fi
RUN npm install --production && rm -f .npmrc
COPY ./worker .

# --- STAGE 3: Final Runtime ---
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

# Variabili d'ambiente
ENV REDIS_HOST=redis \
    REDIS_URL=redis://redis:6379/0 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/tiledesk-llm \
    # Spostiamo i browser in una cartella specifica per evitare che finiscano in /root
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright 

WORKDIR /tiledesk-llm

# 1. Installazione dipendenze di sistema (incluso Node.js per il tuo worker)
RUN apt update && apt install -y --no-install-recommends \
    poppler-utils exiftool curl gnupg ca-certificates libatomic1 \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_18.x nodistro main" | tee /etc/apt/sources.list.d/nodesource.list \
    && apt update && apt install -y nodejs \
    && rm -rf /var/lib/apt/lists/*

# 2. Copia i file dai builder
COPY --from=python-builder /usr/local /usr/local
COPY --from=node-builder /usr/src/app /usr/src/app
COPY . .

# 3. Installazione Playwright e dipendenze usando Python (UV)
# Questo sostituisce "npx playwright install-deps" evitando l'errore npx not found
RUN uv pip install --system --no-cache playwright \
    && playwright install-deps chromium \
    && playwright install chromium \
    && python -m nltk.downloader punkt punkt_tab averaged_perceptron_tagger averaged_perceptron_tagger_eng stopwords \
    # Pulizia finale della cache apt che playwright install-deps potrebbe aver ricreato
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# 4. Download Modelli (GLiNER = lgraph NER default, only in images built with the graph extras)
ARG DOWLOADMODEL=false
RUN if [ "$DOWLOADMODEL" != "true" ]; then \
    python -c "from transformers import AutoModelForSequenceClassification; AutoModelForSequenceClassification.from_pretrained('naver/splade-cocondenser-ensembledistil');" && \
    python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2');" && \
    python -c "import importlib.util as u; u.find_spec('gliner') and __import__('gliner').GLiNER.from_pretrained('urchade/gliner_multi-v2.1')"; \
    fi

EXPOSE 8000 3009
RUN chmod +x /tiledesk-llm/entrypoint.sh
ENTRYPOINT ["sh","-c","/tiledesk-llm/entrypoint.sh & node /usr/src/app/index.js"]
