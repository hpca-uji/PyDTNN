"""Dynamic library loader utilities"""

import ctypes
import errno
import functools
import itertools
import logging
import os
import shutil
import sys
from collections.abc import Iterable
from importlib import metadata, resources
from importlib.resources.abc import Traversable
from pathlib import Path

from pydtnn import package_name

__all__ = (
    "lib_names",
    "list_distribution",
    "list_resources",
    "load_library",
    "path_insert",
    "top_levels",
    "which",
)

logger = logging.getLogger(__name__)


def path_insert(path: str, value: str, index: int = 0) -> str:
    """Insert (if needed) a value into a PATH-like variable"""
    paths = path.split(os.pathsep) if path else []
    if value not in paths:
        paths.insert(index, value)
    return os.pathsep.join(paths)


def top_levels(name: str) -> Iterable[str]:
    """Get top levels from package"""
    for top, dists in metadata.packages_distributions().items():
        if name in dists:
            yield top


def ver_expand(ver: str, min: int = 0) -> Iterable[str]:
    """Generate version specifiers"""
    vers = ver.split(".") if ver else []
    return [".".join(vers[:i]) for i in range(len(vers), min, -1)]


def lib_names(name: str, ver: str = "") -> Iterable[str]:
    """Generate posible library filenames"""
    pres = ["lib", ""]
    seps = [".", "-", "_"]

    vers = ver.split(",") if ver else []
    vers = list(itertools.chain.from_iterable(map(ver_expand, vers)))
    vers.append("")

    # Define template
    match sys.platform:
        case "win32":
            seps = ["-", "_", "."]
            tmp = "{name}{ver}.dll"
        case "darwin":
            tmp = "{name}{ver}.dylib"
        case _:
            tmp = "{name}.so{ver}"

    # Compute posibilites
    libs = set()
    for pver, pre, sep in itertools.product(vers, pres, seps):
        kwds = {"name": name, "ver": ""}
        if pre:
            kwds["name"] = f"{pre}{name}"
        if pver:
            kwds["ver"] = f"{sep}{pver}"
        lib = tmp.format(**kwds)
        if lib in libs:
            continue
        libs.add(lib)
        yield lib


def list_distribution(name: str) -> Iterable:
    """List distribution contents"""
    try:
        paths = metadata.files(name) or []
    except metadata.PackageNotFoundError:
        paths = []
    else:
        paths = [path.locate() for path in paths]
    return paths


def list_resources(name: str) -> Iterable:
    """List resource container contents"""

    def walk(path: Traversable) -> Iterable[Traversable]:
        yield path
        if not path.is_dir():
            return
        for child in path.iterdir():
            yield from walk(child)

    try:
        path = resources.files(name)
    except ModuleNotFoundError:
        paths = []
    else:
        paths = list(walk(path))
    return paths


@functools.cache
def load_library(name: str, ver: str = "", src: str = package_name) -> ctypes.CDLL:
    """
    Loads an external library using ctypes.

    name: without prefix or suffix
    src: source package
    ver: full version

    NOTE: Supports only concrete sources
    """

    # Define loader
    match sys.platform:
        case "win32":
            loader = ctypes.windll.LoadLibrary  # pyright: ignore[reportAttributeAccessIssue]
        case _:
            loader = ctypes.cdll.LoadLibrary

    # Explore package
    order = list(lib_names(name, ver))
    libs = frozenset(order)
    srcs = src.split(",")

    def entry_name(entry):  # pyright: ignore[reportMissingParameterType]  # noqa: ANN001
        return entry.name

    env = []
    for pkg in srcs:
        env.extend(list_distribution(pkg))
        for top in top_levels(pkg):
            env.extend(list_resources(top))

    env = [
        entry for entry in env if isinstance(entry, Path) and entry.name in libs and entry.exists()
    ]

    env.sort(key=entry_name)
    env = {
        entry: list(map(str, entries)) for entry, entries in itertools.groupby(env, key=entry_name)
    }

    # Find library
    logger.debug(f"DLL finding {name!r} ({ver or 'any'} in {src!r} preferred)")
    for lib in order:
        for entry in env.get(lib, []):
            module = loader(entry)
            logger.debug(f"DLL loaded {lib!r} (from environment)")
            return module

        try:
            module = loader(lib)
        except Exception as exc:
            logger.debug(f"DLL error {lib!r}", exc_info=exc)
        else:
            logger.debug(f"DLL loaded {lib!r} (from system)")
            return module

    logger.debug(f"DLL missing {name!r}")
    raise FileNotFoundError(errno.ENOENT, f"No library named {name!r}", name)


@functools.cache
def which(name: str, mode: int = os.F_OK | os.X_OK, src: str = package_name) -> str:
    """
    Find an executable

    src: source package

    NOTE: Supports only concrete sources
    """

    # Explore package
    srcs = src.split(",")

    env = []
    for pkg in srcs:
        env.extend(list_distribution(pkg))
        for top in top_levels(pkg):
            env.extend(list_resources(top))

    env = [
        str(entry)
        for entry in env
        if isinstance(entry, Path) and entry.name == name and os.access(entry, mode)
    ]

    # Find executable
    logger.debug(f"EXE finding {name!r} ({src!r} preferred)")
    for entry in env:
        logger.debug(f"EXE found {name!r} (from environment)")
        return entry

    if entry := shutil.which(name, mode):
        logger.debug(f"EXE found {name!r} (from system)")
        return entry

    logger.debug(f"EXE missing {name!r}")
    raise FileNotFoundError(errno.ENOENT, f"No executable named {name!r}", name)
