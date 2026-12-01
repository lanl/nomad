"""Shared Sphinx presentation for builds orchestrated by docs/poly.py."""

from __future__ import annotations

import json
import os


def configure(namespace: dict) -> None:
    data = json.loads(os.environ["POLYVERSION_DATA"])
    current = data["current"]
    namespace.setdefault("html_context", {})["nomad_versions"] = data
    namespace["release"] = current
    namespace["html_title"] = f"Nomad {current} documentation"
    # Historical notebooks may require a running model server or GPU.
    namespace["nb_execution_mode"] = "off"
    namespace.setdefault("templates_path", []).insert(0, "_versioned/templates")
    namespace.setdefault("html_static_path", []).append("_versioned/static")
    namespace.setdefault("html_css_files", []).append("versions.css")
    namespace.setdefault("exclude_patterns", []).append("_versioned")

    options = namespace.setdefault("html_theme_options", {})
    options["source_branch"] = current
    repository = namespace["source_repository"]
    options["source_view_link"] = f"{repository}/blob/{current}/docs/{{filename}}"
    options["source_edit_link"] = f"{repository}/edit/{current}/docs/{{filename}}"
    if current != data["latest"]:
        options["announcement"] = "Documentation version notice"

    # Repository links in the content should also refer to this revision.
    for name, (url, caption) in namespace.get("extlinks", {}).items():
        if url.startswith(f"{repository}/blob/main/"):
            namespace["extlinks"][name] = (
                url.replace("/blob/main/", f"/blob/{current}/", 1),
                caption,
            )
