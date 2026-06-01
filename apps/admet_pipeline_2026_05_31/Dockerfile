FROM continuumio/miniconda3

# admet-ai requires Python <3.13; pin to 3.12
RUN conda install -y python=3.12 && conda clean -afy

ENV USER=silva \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONPATH=/opt/admet

# Install all Python dependencies
RUN pip install --no-cache-dir setuptools git+https://github.com/swansonk14/admet_ai.git@9c8430862b2afd997ff1d314b30bda4418fa9b33 rdkit scipy requests pandas

# Copy shared scientific core into the image at a stable, importable location
RUN mkdir -p /opt/admet
COPY admet_utils.py /opt/admet/admet_utils.py

WORKDIR /workspace
