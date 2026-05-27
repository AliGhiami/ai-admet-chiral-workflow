FROM continuumio/miniconda3

ENV USER=silva \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONPATH=/opt/admet

# Install all Python dependencies
RUN pip install --no-cache-dir admet-ai rdkit scipy requests pandas

# Copy shared scientific core into the image at a stable, importable location
RUN mkdir -p /opt/admet
COPY admet_utils.py /opt/admet/admet_utils.py

WORKDIR /workspace
