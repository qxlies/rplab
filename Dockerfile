FROM python:3.13-slim
WORKDIR /src
COPY . .
RUN pip install --no-cache-dir .
RUN useradd --system --no-create-home rplab
USER rplab
WORKDIR /config
# Inside a container the server must listen on every interface, so it needs a token.
ENV RPLAB_HOST=0.0.0.0 PYTHONUNBUFFERED=1
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:' + (os.environ.get('RPLAB_PORT') or '8090') + '/health', timeout=2)"
STOPSIGNAL SIGTERM
ENTRYPOINT ["rplab"]
CMD ["serve"]
