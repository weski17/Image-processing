# Reproduces the lab results without a desktop: the figures of the README are computed from the input images.
# The interactive scripts open windows and stay meant for a desktop (see README).
FROM python:3.9-slim
WORKDIR /app
# Versions of the CI: the headless OpenCV build, because the container has no display.
RUN pip install --no-cache-dir numpy==2.0.2 opencv-python-headless==4.11.0.86
RUN useradd --create-home lab
COPY --chown=lab:lab . .
USER lab
CMD ["python", "tools/make_figures.py"]
