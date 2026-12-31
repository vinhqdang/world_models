def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running test, run with RUN_SLOW=1")
