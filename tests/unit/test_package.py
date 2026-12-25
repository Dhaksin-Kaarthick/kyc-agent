from importlib.metadata import version


def test_package_imports() -> None:
    assert version("kyc") == "0.1.0"
