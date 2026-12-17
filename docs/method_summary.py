"""Build filtered autosummary tables of a class's methods."""

import ast
import inspect
from fnmatch import fnmatchcase
from pkgutil import resolve_name
from textwrap import dedent

from docutils import nodes
from docutils.parsers.rst import directives
from myst_parser.mocking import MockState
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective


def _decorated_methods(cls: type, decorator: str) -> set[str]:
    """Match decorators as written, including calls such as @pytest.fixture(...)."""
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):
        return set()
    definition = ast.parse(dedent(source)).body[0]
    if not isinstance(definition, ast.ClassDef):
        return set()
    return {
        method.name
        for method in definition.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        for item in method.decorator_list
        if ast.unparse(item.func if isinstance(item, ast.Call) else item) == decorator
    }


class MethodSummary(SphinxDirective):
    required_arguments = 1
    option_spec = {
        "match": directives.unchanged_required,
        "decorator": directives.unchanged_required,
        "header": directives.unchanged_required,
    }

    def run(self) -> list[nodes.Node]:
        class_path = self.arguments[0]
        try:
            cls = resolve_name(class_path)
        except (AttributeError, ImportError, ValueError) as exc:
            raise self.error(f"Could not import {class_path}: {exc}") from exc
        if not inspect.isclass(cls):
            raise self.error(f"{class_path} must be a class.")

        pattern = self.options.get("match", "[!_]*")
        decorator = self.options.get("decorator")
        decorated = {}
        for base in cls.__mro__:
            if source := getattr(inspect.getmodule(base), "__file__", None):
                self.env.note_dependency(source)
            if decorator:
                decorated[base] = _decorated_methods(base, decorator)

        owners = {}
        for attr in inspect.classify_class_attrs(cls):
            owner = attr.defining_class
            if not fnmatchcase(attr.name, pattern):
                continue
            if decorator:
                if attr.name not in decorated.get(owner, ()):
                    continue
            elif attr.kind not in {"method", "class method", "static method"}:
                continue
            owners[f"{owner.__module__}.{owner.__qualname__}.{attr.name}"] = owner

        if not owners:
            return []
        module_prefix = self.env.ref_context.get("py:module", "") + "."
        entries = [f"   ~{name.removeprefix(module_prefix)}" for name in owners]
        markup = "\n".join([".. autosummary::", "   :signatures: none", "", *entries])
        if isinstance(self.state, MockState):
            # Autosummary emits reStructuredText roles, including in docstrings.
            markup = f"```{{eval-rst}}\n{markup}\n```"
        result = self.parse_text_to_nodes(markup)
        for block in result:
            for body in list(block.findall(nodes.tbody)):
                # Relative roles in a docstring refer to its defining class.
                for row in body.children:
                    name_ref, *summary_refs = row.findall(addnodes.pending_xref)
                    owner = owners[name_ref["reftarget"]]
                    for ref in summary_refs:
                        if ref["refdomain"] == "py":
                            ref["py:module"] = owner.__module__
                            ref["py:class"] = owner.__qualname__
                if header := self.options.get("header"):
                    first, _, second = header.partition(",")
                    cells = [
                        nodes.entry("", nodes.paragraph(text=label.strip()))
                        for label in (first, second)
                    ]
                    headings = nodes.thead("", nodes.row("", *cells))
                    body.parent.insert(body.parent.index(body), headings)
        return result


def setup(app: Sphinx) -> dict[str, bool]:
    app.setup_extension("sphinx.ext.autosummary")
    app.add_directive("method-summary", MethodSummary)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
