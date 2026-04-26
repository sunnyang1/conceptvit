"""Installation and import sanity tests for ConceptViT."""

from __future__ import annotations


def test_version() -> None:
    """Verify that the package exposes the expected version string."""
    import conceptvit

    assert conceptvit.__version__ == "0.1.0"


def test_import() -> None:
    """Verify that all major sub-packages are importable."""
    import conceptvit
    import conceptvit.models
    import conceptvit.core
    import conceptvit.train
    import conceptvit.serve
    import conceptvit.optim

    assert hasattr(conceptvit, "__version__")
