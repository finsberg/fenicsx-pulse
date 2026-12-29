"""Merge a TOML config with environment variables, ``--set`` overrides and CLI flags.

Precedence (lowest to highest): TOML file < ``PULSE_*`` env vars < ``--set`` < flags.
"""

import hashlib
import importlib.resources
import json
import os
import re
import shlex
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import toml
from pint import Quantity
from pydantic import ValidationError

from .config import ALL_MODELS, Config, ConfigError, TableProfile

ENV_PREFIX = "PULSE_"

# Canonical spelling of every config field name, keyed by its lower-case form, so that
# upper-case env vars (PULSE_SOLVER__MAX_HALVINGS) and sloppy --set keys map onto their
# correctly-cased field name.
_KEY_CASE: dict[str, str] = {
    name.lower(): name for model in ALL_MODELS for name in model.model_fields
}


def _canonical(key: str) -> str:
    return _KEY_CASE.get(key.lower(), key)


def parse_value(raw: str) -> Any:
    """Parse ``raw`` as a TOML literal, falling back to the plain string."""
    try:
        return toml.loads(f"v = {raw}")["v"]
    except toml.TomlDecodeError:
        return raw


def apply_override(data: dict, dotted: str, value: Any) -> None:
    parts = [_canonical(p) for p in dotted.split(".")]
    node: Any = data
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if isinstance(node, list):
            if not part.isdigit() or int(part) >= len(node):
                raise ConfigError(
                    f"{dotted}: list index {part!r} out of range (length {len(node)})",
                )
            if last:
                node[int(part)] = value
            else:
                node = node[int(part)]
            continue
        if not isinstance(node, dict):
            raise ConfigError(
                f"{dotted}: {'.'.join(parts[:i])!r} is not a table, cannot set {part!r}",
            )
        if last:
            node[part] = value
        else:
            node = node.setdefault(part, {})


def env_overrides(
    environ: Mapping[str, str],
    prefix: str = ENV_PREFIX,
) -> list[tuple[str, Any]]:
    """The config overrides in ``environ``: ``<prefix><SECTION>__<KEY>`` variables only.

    Variables without ``__`` (``PULSE_MAX_STEPS``, ``PULSE_DYNAMIC``, ...) configure other things
    and are skipped; one that starts with a section name and a single ``_``
    (``PULSE_SOLVER_MAX_HALVINGS``) is probably a typo for ``PULSE_SOLVER__MAX_HALVINGS`` and warns.
    """
    out = []
    for key, raw in sorted(environ.items()):
        if not key.startswith(prefix) or len(key) == len(prefix):
            continue
        name = key[len(prefix) :]
        if "__" not in name:
            section, _, rest = name.partition("_")
            if section.lower() in Config.model_fields and rest:
                warnings.warn(
                    f"Ignoring {key}: config overrides are {prefix}<SECTION>__<KEY>, "
                    f"did you mean {prefix}{section}__{rest}?",
                    stacklevel=2,
                )
            continue
        dotted = ".".join(_canonical(p) for p in name.split("__"))
        out.append((dotted, parse_value(raw)))
    return out


def _parse_set(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise ConfigError(f"--set expects KEY=VALUE, got {item!r}")
    key, raw = item.split("=", 1)
    return key.strip(), parse_value(raw.strip())


def _looks_like_value(token: str) -> bool:
    """True if ``token`` is a PETSc option *value*, not the next ``-option`` flag.

    A token that doesn't start with ``-`` is always a value. One that does start with ``-`` is
    normally the next flag (``-ksp_type cg -pc_type hypre``), but PETSc options also take
    negative numbers as values (``-ksp_rtol -1e-6``); those must not be mistaken for a flag.
    """
    if not token.startswith("-"):
        return True
    try:
        float(token)
    except ValueError:
        return False
    return True


def parse_petsc_options(s: str) -> dict[str, str | bool]:
    tokens = shlex.split(s)
    out: dict[str, str | bool] = {}
    i = 0
    while i < len(tokens):
        key = tokens[i].lstrip("-")
        if i + 1 < len(tokens) and _looks_like_value(tokens[i + 1]):
            out[key] = tokens[i + 1]
            i += 2
        else:
            out[key] = True
            i += 1
    return out


def _format_validation_error(err: ValidationError) -> str:
    lines = ["Invalid configuration:"]
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        lines.append(f"  {loc}: {e['msg']}")
    return "\n".join(lines)


def _resolve(base: Path, p: Path) -> Path:
    return p if p.is_absolute() else (base / p).resolve()


# "<package>:<file>", e.g. "circulation:regazzoni2020.ode". The package name has at least two
# characters, so a Windows drive letter ("C:...") is never taken for one.
_PACKAGE_FILE = re.compile(r"^([A-Za-z_][\w.]+):(?![/\\])(.+)$")


def _package_file(value: str, what: str) -> Path | None:
    """The file ``"<package>:<file>"`` names inside an installed package, or None if ``value``
    is a plain path."""
    match = _PACKAGE_FILE.match(value)
    if match is None:
        return None
    package, resource = match.groups()
    try:
        root = importlib.resources.files(package)
    except (ModuleNotFoundError, TypeError) as e:
        raise ConfigError(
            f"{what}: package {package!r} is not installed (pip install {package})",
        ) from e
    path = Path(str(root / resource))
    if not path.is_file():
        raise ConfigError(f"{what}: {resource!r} is not a file of package {package!r} ({path})")
    return path.resolve()


def load_config(
    path: Path,
    sets: Sequence[str] = (),
    environ: Mapping[str, str] | None = None,
    output_folder: Path | None = None,
    petsc_options: str | None = None,
    env_prefix: str = ENV_PREFIX,
) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Configuration file {path} does not exist.")
    try:
        data = toml.loads(path.read_text())
    except toml.TomlDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from e

    environ = os.environ if environ is None else environ
    for dotted, value in env_overrides(environ, prefix=env_prefix):
        apply_override(data, dotted, value)
    for item in sets:
        apply_override(data, *_parse_set(item))
    if petsc_options:
        solver = data.setdefault("solver", {})
        solver["petsc_options"] = {
            **solver.get("petsc_options", {}),
            **parse_petsc_options(petsc_options),
        }

    try:
        conf = Config.model_validate(data)
    except ValidationError as e:
        raise ConfigError(_format_validation_error(e)) from e

    base = path.parent.resolve()
    conf.geometry.folder = _resolve(base, conf.geometry.folder)
    if conf.geometry.type == "file":
        conf.geometry.path = _resolve(base, conf.geometry.path)
        if conf.geometry.recipe is not None:
            conf.geometry.recipe = _resolve(base, conf.geometry.recipe)
    conf.output.folder = _resolve(base, conf.output.folder)
    for load in conf.load:
        if isinstance(load.profile, TableProfile) and load.profile.file is not None:
            load.profile.file = _resolve(base, load.profile.file)
    circulation = conf.circulation
    if circulation.type in ("split", "monolithic"):
        packaged = _package_file(str(circulation.ode_file), "circulation.ode_file")
        circulation.ode_file = packaged or _resolve(base, circulation.ode_file)
        if not circulation.ode_file.is_file():
            raise ConfigError(f"circulation.ode_file: {circulation.ode_file} does not exist")
    if conf.prestress is not None:
        conf.prestress.cache_folder = _resolve(base, conf.prestress.cache_folder)
    if output_folder is not None:
        conf.output.folder = Path(output_folder).resolve()
    return conf


def _format_quantity(q: Quantity) -> str:
    """Format ``q`` so re-parsing it round-trips the magnitude's type exactly.

    ``str(quantity)`` uses ``"/"`` for units with a negative exponent (e.g. ``"1400 /
    centimeter"``), and pint's parser evaluates that as a division, silently promoting an
    integer magnitude to a float. Spelling every unit with an explicit ``**`` exponent instead
    (``"1400 centimeter**-1"``) avoids the division and round-trips losslessly, which matters
    because ``physics_hash`` must not change just because a config was dumped and reloaded.
    """
    magnitude, unit_exponents = q.to_tuple()
    parts = [f"{name}**{exp}" if exp != 1 else name for name, exp in unit_exponents]
    return f"{magnitude} {' * '.join(parts)}".strip()


def _toml_safe(value: Any) -> Any:
    if isinstance(value, Quantity):
        return _format_quantity(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _toml_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_toml_safe(v) for v in value]
    return value


def dump_config(conf: Config, path: Path) -> None:
    # mode="python" hands back raw pint.Quantity objects so we can format them ourselves
    # (see _format_quantity); pydantic-pint's core schema declares a str return type for this
    # field regardless of mode, so pydantic warns about the "unexpected" Quantity value even
    # though returning it is exactly what mode="python" is documented to do. Harmless; silenced
    # so it doesn't drown out real warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
        dumped = conf.model_dump(mode="python", exclude_none=True)
    data = _toml_safe(dumped)
    Path(path).write_text(toml.dumps(data))


def file_hash(path: Path) -> str:
    path = Path(path)
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError as e:
        raise ConfigError(f"{path}: file not found") from e


def _file_geometry_physics(geometry: Any, dumped: dict[str, Any]) -> dict[str, Any]:
    """The `[geometry]` entries of a `type = "file"` that are physics.

    Neither the paths nor the unit (the file's own) are. The order of the built file's cells, and
    a unit the config had to give because the file records none, are only known once the file is
    read: `CLIGeometry.file_id` holds them, and is compared beside this hash.
    With a recipe the file is what the recipe, and the files it reads, make (cardiac-geometriesx
    records both in the built file, and `resolve` gives them without building it), without one it
    is the file's contents.
    Not collective (the recipe is read on this rank), so it can be taken on rank 0 alone.
    """
    from mpi4py import MPI

    for key in ("path", "recipe", "folder", "unit"):
        dumped.pop(key, None)
    if geometry.recipe is None:
        dumped["file"] = file_hash(geometry.path)
        return dumped
    from cardiac_geometries import recipe

    try:
        resolved = recipe.resolve(geometry.recipe, MPI.COMM_SELF)
    except (ValueError, FileNotFoundError) as e:
        raise ConfigError(f"geometry.recipe {geometry.recipe}: {e}") from e
    dumped["recipe"] = resolved.recipe
    dumped["inputs"] = resolved.inputs
    return dumped


def drop_unset_region_keys(material: dict[str, Any]) -> None:
    """Drop the region keys added after 0.13.2 while they are unset, so old hashes hold.

    Shared by `physics_hash` and the prestress hash. Edits the dumped material in place.
    """
    for dumped in material.get("region", []):
        for key in ("markers", "scale"):
            if dumped.get(key, 0) is None:
                dumped.pop(key)


def physics_hash(conf: Config) -> str:
    """Hash of everything that must not change across a restart (or between run and post).

    Excludes the run length (``time.end_time``/``num_steps``: the *effective* ``dt`` and the
    start time are hashed instead, so a changed ``dt`` is caught however it is spelled),
    ``[output]``, ``[postprocess]`` and ``[solver]`` (``max_halvings``/``petsc_options`` only
    change how a step is solved, not the physics: after a solver failure, exit code 2, a run may
    be restarted with more halvings or other PETSc options); replaces table CSV paths and
    ``circulation.ode_file`` by their contents' hash; drops ``prestress.cache_folder``; keeps
    ``geometry.folder`` only for ``type = "folder"``, where it *is* the mesh.
    """
    data = conf.model_dump(
        mode="json",
        exclude={"output": True, "postprocess": True, "solver": True},
    )
    data["time"] = {"start_time": conf.time.start_s(), "dt": conf.time.dt_s()}
    for dumped, load in zip(data["load"], conf.load):
        profile = load.profile
        if isinstance(profile, TableProfile) and profile.file is not None:
            dumped["profile"]["file"] = file_hash(profile.file)
        for key in ("period", "peak"):  # added after 0.11: keep old hashes while unset
            if dumped["profile"].get(key, 0) is None and not isinstance(profile, TableProfile):
                dumped["profile"].pop(key)
    if data["geometry"].get("type") != "folder":
        data["geometry"].pop("folder", None)
    if conf.geometry.type == "file":
        data["geometry"] = _file_geometry_physics(conf.geometry, data["geometry"])
    drop_unset_region_keys(data["material"])
    if data["geometry"].get("ldrb", 0) is None:  # added after 0.11: keep old hashes
        data["geometry"].pop("ldrb")
    # `bcs.robin.normal` (added after 0.11) is dropped where the BC still does what it did
    # before it existed: springs acted along the current normal, and dashpots along the
    # reference normal, ignoring `perpendicular`. Unset means exactly that. Anything else is
    # new physics and gets a new hash.
    for dumped, robin in zip(data["bcs"]["robin"], conf.bcs.robin):
        legacy = "reference" if robin.damping else "current"
        perpendicular_dashpot = robin.damping and robin.perpendicular
        if robin.normal in (None, legacy) and not perpendicular_dashpot:
            dumped.pop("normal")
    # Sections and fields added after pulse 0.11 are dropped while they hold their defaults,
    # so that checkpoints written before they existed keep the same hash and still restart.
    if conf.circulation.type == "none":
        data.pop("circulation", None)
    elif conf.circulation.type in ("split", "monolithic"):
        data["circulation"]["ode_file"] = file_hash(conf.circulation.ode_file)
    if conf.prestress is None:
        data.pop("prestress", None)
    else:
        data["prestress"].pop("cache_folder", None)
    blob = json.dumps(data, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()
