import rebco_ai


def test_package_imports_and_has_version():
    assert isinstance(rebco_ai.__version__, str)
