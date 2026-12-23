# The image that untrusted tests run in. There is no internet during a run, so
# every package a repo's tests need must be installed here.
FROM python:3.11-slim

RUN pip install --no-cache-dir pytest==9.2.0 freezegun==1.5.5

# A normal user, so the tests don't run as root
RUN useradd --uid 1000 --no-create-home tester
USER 1000

COPY entry.py /entry.py

# -I makes Python ignore files and settings that come from the repo
ENTRYPOINT ["python", "-I", "/entry.py"]
