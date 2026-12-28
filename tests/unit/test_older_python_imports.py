"""Every module imports on Python 3.12 and 3.13, which evaluate annotations when a function or class is defined.

`def _write(target: Path, ...)` in a module that never imported `Path` passed CI on 3.14, which evaluates annotations
only when asked, and made `import localharness.tools.builtin.write_tool` raise NameError on the 3.12 and 3.13 the
package declares. This asks for every annotation the way 3.12 and 3.13 compute them at import, so 3.14 fails too.
"""
from __future__ import annotations

import subprocess
import sys

_SWEEP = r"""
import __future__, importlib, inspect, pkgutil, sys
import localharness

try:
    import annotationlib  # 3.14+: annotations are computed on request; VALUE computes them as 3.12/3.13 did at import
    def annotations_of(obj):
        return annotationlib.get_annotations(obj, format=annotationlib.Format.VALUE)
except ImportError:  # 3.12/3.13: importing the module already computed every one of these
    annotations_of = inspect.get_annotations

def defined_in(holder, module, seen):
    for obj in list(vars(holder).values()):
        if isinstance(obj, (staticmethod, classmethod)):
            obj = obj.__func__
        found = [obj.fget, obj.fset, obj.fdel] if isinstance(obj, property) else [obj]
        for obj in found:
            if inspect.isfunction(obj):
                obj = inspect.unwrap(obj)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)) or id(obj) in seen:
                continue
            if getattr(obj, "__module__", None) == module.__name__:
                seen.add(id(obj))
                yield obj
                if inspect.isclass(obj):
                    yield from defined_in(obj, module, seen)

names = [m.name for m in pkgutil.walk_packages(localharness.__path__, "localharness.") if not m.name.endswith(".__main__")]
failed, checked = [], 0
for name in names:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        failed.append(f"{name}: {type(exc).__name__}: {exc}")
        continue
    if getattr(module, "annotations", None) is __future__.annotations:
        continue  # every annotation there is a string on every Python
    for obj in [module, *defined_in(module, module, set())]:
        checked += 1
        try:
            annotations_of(obj)
        except Exception as exc:
            failed.append(f"{name}.{getattr(obj, '__qualname__', '')}: {type(exc).__name__}: {exc}")
print(f"{len(names)} modules, {checked} annotated objects")
print("\n".join(failed))
sys.exit(bool(failed))
"""


def test_every_annotation_evaluates_as_python_3_12_would_at_import():
    done = subprocess.run([sys.executable, "-c", _SWEEP], capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr[-2000:]
