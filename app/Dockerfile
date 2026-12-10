FROM python:3.11-slim

# Hugging Face Spaces runs the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# CPU-only PyTorch (much smaller than the GPU build), then the rest
RUN pip install --no-cache-dir --user torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# download XLM-R and the Stanza models once, at build time, so startup is fast
RUN python -c "from transformers import AutoModel, AutoTokenizer; AutoModel.from_pretrained('xlm-roberta-base'); AutoTokenizer.from_pretrained('xlm-roberta-base')"
RUN python -c "import stanza; stanza.download('lv', processors='tokenize,pos,lemma,depparse')"
RUN python -c "import stanza; stanza.download('lt', processors='tokenize,pos,lemma,depparse')"

COPY --chown=user . .

# 1 worker = 1 copy of the model in memory; a long timeout because the first request is slow
CMD ["gunicorn", "-b", "0.0.0.0:7860", "-w", "1", "--threads", "4", "--timeout", "180", "app:app"]
