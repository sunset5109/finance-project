"""Trivial smoke test that core dependencies and the package import cleanly."""


def test_package_and_dependencies_import():
    import contagion
    import matplotlib
    import networkx
    import numpy
    import pandas
    import scipy

    assert contagion.__version__ == "0.1.0"
    assert numpy.__version__
    assert scipy.__version__
    assert pandas.__version__
    assert matplotlib.__version__
    assert networkx.__version__
