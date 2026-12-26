"""Sphinx configuration for Swarm Seek."""

from __future__ import annotations

import os
from importlib.metadata import version as installed_version

project = "Swarm Seek"
author = "Travis Kessler"
copyright = "2026, Travis Kessler"
release = version = installed_version("swarm-seek")
if "dev" in release:
    tags.add("development")  # noqa: F821 (from Sphinx)

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

templates_path = ["_templates"]

html_theme = "furo"
html_title = f"Swarm Seek {release}"
html_static_path = ["_static"]
# Read the Docs sets this address. Canonical links and link previews need it.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_context = {"base_url": html_baseurl}
html_theme_options = {
    "source_repository": "https://github.com/tjkessler/swarm-seek/",
    "source_branch": "main",
    "source_directory": "docs/source/",
    # The background of the dark figures.
    "dark_css_variables": {"color-background-primary": "#0d1117"},
}
if "dev" in release:
    html_theme_options["announcement"] = (
        f"Unreleased version {release.split('.dev')[0]}: "
        '<a href="https://swarm-seek.readthedocs.io/en/latest/installation.html">'
        "how to install it</a>"
    )

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "show-inheritance": True,
}

autodoc_typehints = "description"
autodoc_type_aliases = {"ArrayLike": "numpy.typing.ArrayLike"}
autodoc_typehints_description_target = "documented_params"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
    "optuna": ("https://optuna.readthedocs.io/en/stable/", None),
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
