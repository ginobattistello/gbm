"""Optional JAX features must not become required at package import."""

from types import SimpleNamespace

import pytest

from gbmtoolbox import optimization


@pytest.mark.parametrize(
    "settings,expected_keys",
    [
        ({}, []),
        ({"jax_compilation_cache_dir": "/chosen/cache"}, []),
        ({"jax_compilation_cache_dir": None}, ["jax_compilation_cache_dir"]),
        (
            {"jax_compilation_cache_dir": None, "jax_persistent_cache_min_compile_time_secs": 1.0},
            ["jax_compilation_cache_dir", "jax_persistent_cache_min_compile_time_secs"],
        ),
    ],
)
def test_optional_cache_configuration_respects_available_features(settings, expected_keys):
    updates = []
    config = SimpleNamespace(**settings, update=lambda key, value: updates.append((key, value)))
    optimization._configure_compilation_cache(config)
    assert [key for key, _ in updates] == expected_keys
    if updates:
        assert updates[0][1].endswith(".cache/gbmtoolbox/jax")
