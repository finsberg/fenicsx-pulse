import os
import subprocess
import sys
import textwrap

import pint
import pytest
from pydantic import BaseModel

import pulse
import pulse.units
from pulse.cli.config import Pressure

try:
    import beat.units  # noqa: F401

    have_beat = True
except ImportError:  # pragma: no cover
    have_beat = False


def test_ureg_is_the_application_registry():
    assert pulse.units.ureg is pint.get_application_registry()


def test_config_quantities_combine_with_variables():
    class M(BaseModel):
        p: Pressure

    parsed = M(p="2 kPa").p
    var = pulse.Variable(1.0, "Pa")
    total = pint.get_application_registry().Quantity(1.0, "Pa") + parsed
    assert total.to("Pa").magnitude == pytest.approx(2001.0)
    total = parsed + var.value * var.original_unit
    assert isinstance(total, pint.Quantity)
    assert total.to("Pa").magnitude == pytest.approx(2001.0)


STAND_IN = """
from typing import Annotated

import pint
from pint import Quantity
from pydantic_pint import PydanticPintQuantity, set_registry

set_registry(pint.get_application_registry())
Time = Annotated[Quantity, PydanticPintQuantity("ms")]
"""


def _run_in_subprocess(code: str, tmp_path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _compare(imports: tuple[str, str], other: str) -> str:
    """Import both modules in order, parse a quantity in pulse's config and in `other`."""
    first, second = imports
    return textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, ".")
        import {first}
        import {second}
        from pydantic import TypeAdapter

        import pulse.cli.config as pc
        import {other}

        a = TypeAdapter(pc.Time).validate_python("2 s")
        b = TypeAdapter({other}.Time).validate_python("3 ms")
        assert a._REGISTRY is b._REGISTRY, (a._REGISTRY, b._REGISTRY)
        assert (a + b).to("ms").magnitude == 2003.0
        """,
    )


@pytest.mark.skip_in_parallel  # the subprocess cannot initialise MPI under mpirun
@pytest.mark.parametrize("order", [("pulse.cli.config", "other"), ("other", "pulse.cli.config")])
def test_configs_imported_in_either_order_share_a_registry(tmp_path, order):
    (tmp_path / "other.py").write_text(STAND_IN)
    _run_in_subprocess(_compare(order, "other"), tmp_path)


@pytest.mark.skip_in_parallel
@pytest.mark.skipif(not have_beat, reason="beat is not importable")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "beat still has its own UnitRegistry until its track B4 lands; when it does this "
        "passes unexpectedly, which fails the strict xfail: remove this marker then"
    ),
)
def test_beat_and_pulse_configs_share_a_registry(tmp_path):
    _run_in_subprocess(
        _compare(("pulse.cli.config", "beat.cli.config"), "beat.cli.config"),
        tmp_path,
    )
