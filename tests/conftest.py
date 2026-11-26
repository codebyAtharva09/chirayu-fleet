"""Every test writes CMMS closures and streamed readings to a scratch folder, never to the real cmms/ store,
including the API servers that tests start as subprocesses (they inherit the environment)."""
import os
import tempfile


def pytest_configure(config):
    os.environ["CMMS_STORE"] = os.path.join(tempfile.mkdtemp(prefix="teliport-cmms-"), "closures.json")
