import logging

import pytest


@pytest.fixture(autouse=True)
def _tilellm_logs_reach_caplog():
    """log_conf.json (applicato all'import di tilellm.__main__) mette propagate=False sul logger
    "tilellm": giusto in produzione, ma caplog ascolta sulla root. I test sui log lo riattivano."""
    logger = logging.getLogger("tilellm")
    old = logger.propagate
    logger.propagate = True
    yield
    logger.propagate = old
