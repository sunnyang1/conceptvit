"""Visual Recursive Language Model (vRLM) — program generation and sandboxed execution.

Generates Pythonic "programs" (code strings) from image metadata and executes them
inside a restricted environment where only whitelisted functions may be called.
"""
from __future__ import annotations

import ast
import signal
import threading
import time
from typing import Any


class VisualRLM:
    """Lightweight vRLM engine for dynamic visual program synthesis."""

    # Functions that may appear as Call nodes in the generated program.
    WHITELIST: set[str] = {
        "sub_vit",
        "engram_query",
        "route",
        "qttt_adapt",
    }

    def generate_program(self, image_metadata: dict) -> str:
        """Generate a Python program string from image metadata.

        The template chains the standard ConceptViT sub-systems:
        ``sub_vit`` -> ``engram_query`` -> ``route`` -> ``qttt_adapt``.

        Parameters
        ----------
        image_metadata:
            Dictionary expected to contain at least ``detected_concepts`` and
            ``routing_weights``.  Additional keys (e.g. ``roi``, ``features``)
            are injected into the generated code as comments or dict literals.

        Returns
        -------
        str
            Python source code ready for sandboxed execution.
        """
        concepts = image_metadata.get("detected_concepts", [])
        weights = image_metadata.get("routing_weights", [])
        roi = image_metadata.get("roi", "None")

        # Build a readable but deterministic program string.
        lines = [
            "# Auto-generated vRLM program",
            f"concepts = {concepts!r}",
            f"weights = {weights!r}",
            f"roi = {roi!r}",
            "",
            "result = sub_vit(roi)",
            "mem = engram_query(result.get('features', result.get('cls', None)))",
            "route_weights = route(result.get('cls', None))",
            "adapted = qttt_adapt(result.get('query', None), mem.get('keys', None))",
            "",
            "output = {",
            "    'sub_vit': result,",
            "    'engram_query': mem,",
            "    'route': route_weights,",
            "    'qttt_adapt': adapted,",
            "}",
        ]
        return "\n".join(lines)

    def execute(self, program: str, env: dict, max_depth: int = 3) -> dict:
        """Safely execute a vRLM program in a restricted sandbox.

        Validation
        ------------
        1. Parse the program to an AST.
        2. Walk the AST and reject any ``Call`` whose function is not a simple
           ``Name`` in :attr:`WHITELIST`.
        3. Reject ``Import``, ``ImportFrom``, ``ClassDef``, and ``FunctionDef``
           nodes to prevent code injection.

        Execution
        ---------
        The validated program is executed via ``exec()`` inside a dictionary
        that contains *only* the whitelisted callables provided by ``env``.
        A 5-second wall-clock timeout is enforced per step.  Recursive depth
        is tracked via a thread-local counter.

        Parameters
        ----------
        program:
            Python source string.
        env:
            Mapping of whitelisted names to actual callables.  Keys must be a
            subset of :attr:`WHITELIST`.
        max_depth:
            Maximum allowed recursion depth (default 3).

        Returns
        -------
        dict
            Dictionary of all sub-call results produced by the program.

        Raises
        ------
        ValueError
            If the program contains illegal AST nodes.
        TimeoutError
            If execution exceeds the per-step timeout.
        """
        # ------------------------------------------------------------------
        # 1. AST validation
        # ------------------------------------------------------------------
        try:
            tree = ast.parse(program)
        except SyntaxError as exc:
            raise ValueError(f"Invalid program syntax: {exc}") from exc

        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                raise ValueError("Import statements are not allowed in vRLM programs.")
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                raise ValueError("Class/function definitions are not allowed in vRLM programs.")
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    if func.id not in self.WHITELIST:
                        raise ValueError(
                            f"Illegal function call '{func.id}' in vRLM program. "
                            f"Whitelist: {self.WHITELIST}"
                        )
                elif isinstance(func, ast.Attribute):
                    # Allow safe built-in method calls (e.g. dict.get, list.append)
                    safe_attrs = {"get", "keys", "values", "items", "append", "extend", "pop"}
                    if func.attr not in safe_attrs:
                        raise ValueError(
                            f"Illegal attribute call '.{func.attr}' in vRLM program."
                        )
                else:
                    raise ValueError(
                        "Only simple named function calls are allowed in vRLM programs."
                    )

        # Verify env keys are subset of whitelist.
        illegal_env = set(env.keys()) - self.WHITELIST
        if illegal_env:
            raise ValueError(
                f"env contains non-whitelisted keys: {illegal_env}"
            )

        # ------------------------------------------------------------------
        # 2. Build restricted globals
        # ------------------------------------------------------------------
        restricted_globals: dict[str, Any] = {
            "__builtins__": {
                "True": True,
                "False": False,
                "None": None,
                "len": len,
                "range": range,
                "dict": dict,
                "list": list,
                "tuple": tuple,
                "str": str,
                "int": int,
                "float": float,
                "bool": bool,
                "print": print,
                "isinstance": isinstance,
                "hasattr": hasattr,
                "getattr": getattr,
            },
        }
        restricted_globals.update(env)

        # Thread-local depth tracking.
        depth_local = threading.local()
        depth_local.value = 0

        def _depth_guard(func_name: str):
            """Decorator that guards call depth."""
            def wrapper(*args, **kwargs):
                current = getattr(depth_local, "value", 0)
                if current >= max_depth:
                    raise RecursionError(
                        f"Max recursion depth ({max_depth}) exceeded calling '{func_name}'"
                    )
                depth_local.value = current + 1
                try:
                    return env[func_name](*args, **kwargs)
                finally:
                    depth_local.value = current
            return wrapper

        # Wrap every whitelisted callable with the depth guard.
        wrapped_env = {name: _depth_guard(name) for name in self.WHITELIST if name in env}
        restricted_globals.update(wrapped_env)

        # ------------------------------------------------------------------
        # 3. Timed execution
        # ------------------------------------------------------------------
        result_container: dict = {"output": None}

        def _run() -> None:
            local_ns: dict[str, Any] = {}
            exec(program, restricted_globals, local_ns)
            result_container["output"] = local_ns.get("output", local_ns)

        # Use a threading-based timeout so the implementation is portable.
        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        thread.join(timeout=5.0)
        if thread.is_alive():
            raise TimeoutError("vRLM program execution exceeded 5-second limit.")

        output = result_container["output"]
        if not isinstance(output, dict):
            return {"raw_output": output}
        return output
