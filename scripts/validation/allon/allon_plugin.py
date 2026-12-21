"""Pytest plugin (task ALLON): run the existing tests with the four proposed options as
the defaults, and count, per test, that each option was actually used.

    ALLON_OPTIONS=all ALLON_COUNTS=counts.jsonl PYTHONPATH=src:scripts/validation/allon \
        python -m pytest -p allon_plugin [pytest args]

``ALLON_OPTIONS`` is ``all`` or a comma list of ``rng``, ``meander``, ``conv``, ``half``;
unset or empty, the plugin does nothing (and says so). Nothing under ``tests/`` or
``src/`` is edited: the plugin changes the *defaults* in the running process only, which
is what turning the options on by default would do. A value a test sets explicitly
(``drift_displacement="full"``, ``rng_streams: legacy``, ...) is kept, so a test that
compares an option on against off still compares them.

What is changed, and where:

- configuration (``lpdm.config``): the field defaults ``simulation.rng_streams``
  (``independent``), ``turbulence.drift_displacement`` (``half``),
  ``convection.emanuel.mass_consistent_layers`` (true) and
  ``turbulence.meander.stationary_start`` (equal to ``meander.enabled``, since the
  option needs the meander); the models are rebuilt so every config a test builds,
  from YAML, a dict or the classes, gets them;
- direct construction: ``HannaScheme(...)`` without ``drift_displacement`` gets
  ``half`` and without ``meander_stationary_start`` gets ``meander_enabled``;
  ``EmanuelReducedConvection(...)`` without ``mass_consistent_layers`` gets true;
  ``generate_batch_particles(..., run_seed=s)`` without ``rng_streams`` gets
  ``independent`` (the option needs a run seed).

Proof that the options were active (a previous attempt in another task silently had its
option off): per test, the number of objects built with each option on and off, and the
number of times each option's own code ran: Hanna sub-step loops with ``half``, meander
start draws (particles), convection placements by mass (calls), independent release
streams drawn (calls). Written to ``ALLON_COUNTS`` (JSON lines, one per test, with its
outcome) and summarised at the end of the run.

``ALLON_STEP_SPLITTING`` (task COMBO; unset: nothing changes) is one of
``advect_first``, ``turbulence_first``, ``symmetric``: the default of
``simulation.step_splitting`` and of ``HannaScheme(step_splitting=...)`` (decision 0044),
kept where a test sets it. Its counts: schemes built per arrangement, the runtime's
``advection_legs`` per arrangement (dynamic path and the forward harness), the static
path's half-leg weights (``_half_leg_alphas``, symmetric only) and the trailing-leg ground
treatment (``ground_after_advection``).
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from collections import Counter

ALL = ("rng", "meander", "conv", "half")
_STATE: dict = {"options": (), "counts": Counter(), "start": Counter(), "rows": {}}


def _options() -> tuple[str, ...]:
    raw = os.environ.get("ALLON_OPTIONS", "").strip()
    if not raw:
        return ()
    if raw == "all":
        return ALL
    opts = tuple(o.strip() for o in raw.split(",") if o.strip())
    bad = [o for o in opts if o not in ALL]
    if bad:
        raise SystemExit(f"ALLON_OPTIONS: unknown option(s) {bad}; use 'all' or {ALL}")
    return opts


SPLITS = ("advect_first", "turbulence_first", "symmetric")


def _split() -> str:
    raw = os.environ.get("ALLON_STEP_SPLITTING", "").strip()
    if raw and raw not in SPLITS:
        raise SystemExit(f"ALLON_STEP_SPLITTING: {raw!r} is not one of {SPLITS}")
    return raw


def _patch_split(split: str) -> None:
    """``ALLON_STEP_SPLITTING`` (task COMBO): the step order's defaults and counters."""

    import copy

    from lpdm import config as C
    from lpdm.turbulence import base as B
    from lpdm.turbulence import hanna as H

    field = copy.copy(C.SimulationConfig.model_fields["step_splitting"])
    field.default, field.default_factory = split, None
    C.SimulationConfig.model_fields["step_splitting"] = field
    C.SimulationConfig.model_rebuild(force=True)
    C.RunConfig.model_rebuild(force=True)

    orig_h = H.HannaScheme.__init__

    def h_init(self, *a, **kw):
        given = _explicit(orig_h, (self, *a), kw)
        if "step_splitting" not in given:
            kw["step_splitting"] = split
        orig_h(self, *a, **kw)
        _bump(f"hanna_built_split_{self.step_splitting}")

    h_init.__wrapped__ = orig_h
    H.HannaScheme.__init__ = h_init

    orig_legs = B.advection_legs

    def legs(step_splitting, *a, **kw):
        _bump(f"advection_legs_{step_splitting}")
        return orig_legs(step_splitting, *a, **kw)

    B.advection_legs = legs
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if d and d.get("advection_legs") is orig_legs:
            d["advection_legs"] = legs

    orig_alphas = H.HannaScheme._half_leg_alphas

    def alphas(*a, **kw):
        _bump("half_leg_alphas_calls")
        return orig_alphas(*a, **kw)

    H.HannaScheme._half_leg_alphas = staticmethod(alphas)

    orig_ground = B.TurbulenceScheme.ground_after_advection

    def ground(self, *a, **kw):
        _bump("ground_after_advection_calls")
        return orig_ground(self, *a, **kw)

    B.TurbulenceScheme.ground_after_advection = ground


def _bump(key: str, n: int = 1) -> None:
    _STATE["counts"][key] += int(n)


def _explicit(fn, args, kwargs) -> set[str]:
    try:
        # The real signature, through any wrapper of another patch (``__wrapped__``).
        return set(inspect.signature(inspect.unwrap(fn)).bind_partial(*args, **kwargs).arguments)
    except TypeError:
        return set(kwargs)


def _patch_config(opts: tuple[str, ...]) -> None:
    import copy

    from pydantic_core import PydanticUndefined

    from lpdm import config as C

    def set_default(model, name, value=None, factory=None):
        new = copy.copy(model.model_fields[name])  # keeps annotation, strict, description
        if factory is not None:
            new.default, new.default_factory = PydanticUndefined, factory
        else:
            new.default, new.default_factory = value, None
        model.model_fields[name] = new

    if "rng" in opts:
        set_default(C.SimulationConfig, "rng_streams", "independent")
    if "half" in opts:
        set_default(C.TurbulenceConfig, "drift_displacement", "half")
    if "conv" in opts:
        set_default(C.EmanuelConvectionConfig, "mass_consistent_layers", True)
    if "meander" in opts:
        set_default(
            C.MeanderConfig,
            "stationary_start",
            factory=lambda data: bool(data.get("enabled", False)),
        )
    # A config that leaves the whole block out gets the block's default *instance*, built
    # when the class was defined (with the old defaults): build it afresh instead.
    set_default(C.TurbulenceConfig, "meander", factory=C.MeanderConfig)
    set_default(C.ConvectionConfig, "emanuel", factory=C.EmanuelConvectionConfig)
    set_default(C.RunConfig, "convection", factory=C.ConvectionConfig)
    # Children before parents: a parent's schema embeds its children's.
    for m in (
        C.SimulationConfig,
        C.MeanderConfig,
        C.TurbulenceConfig,
        C.EmanuelConvectionConfig,
        C.ConvectionConfig,
        C.RunConfig,
    ):
        m.model_rebuild(force=True)


def _patch_constructors(opts: tuple[str, ...]) -> None:
    from lpdm import release_generator as RG
    from lpdm.convection import emanuel as E
    from lpdm.turbulence import hanna as H

    orig_h = H.HannaScheme.__init__

    def h_init(self, *a, **kw):
        given = _explicit(orig_h, (self, *a), kw)
        if "half" in opts and "drift_displacement" not in given:
            kw["drift_displacement"] = "half"
        if "meander" in opts and "meander_stationary_start" not in given:
            kw["meander_stationary_start"] = bool(kw.get("meander_enabled", False))
        orig_h(self, *a, **kw)
        _bump(f"hanna_built_{self.drift_displacement}")
        if self.meander_enabled:
            _bump(f"meander_built_start_{'on' if self.meander_stationary_start else 'off'}")

    h_init.__wrapped__ = orig_h
    H.HannaScheme.__init__ = h_init

    orig_loop = H.HannaScheme._integrate_vertical_substeps

    import torch

    def loop(self, **kw):
        # Not while torch.compile traces the step core: a Python counter there would put a
        # guard on its value in the graph and force a recompile at every call (the
        # recompile tests would fail because of the plugin, not the options). Compiled
        # steps are counted in `step` below, which runs eagerly around the core.
        if not torch.compiler.is_compiling():
            _bump(f"substep_loops_{self.drift_displacement}")
        return orig_loop(self, **kw)

    H.HannaScheme._integrate_vertical_substeps = loop

    orig_step = H.HannaScheme.step

    def step(self, *a, **kw):
        _bump(f"hanna_steps_{self.drift_displacement}")
        return orig_step(self, *a, **kw)

    H.HannaScheme.step = step

    orig_draws = H.HannaScheme._meander_start_draws

    def draws(self, n_particles, *a, **kw):
        _bump("meander_start_particles", n_particles)
        return orig_draws(self, n_particles, *a, **kw)

    H.HannaScheme._meander_start_draws = draws

    orig_e = E.EmanuelReducedConvection.__init__

    def e_init(self, *a, **kw):
        given = _explicit(orig_e, (self, *a), kw)
        if "conv" in opts and "mass_consistent_layers" not in given:
            kw["mass_consistent_layers"] = True
        orig_e(self, *a, **kw)
        _bump(f"emanuel_built_mcl_{'on' if self.mass_consistent_layers else 'off'}")

    e_init.__wrapped__ = orig_e
    E.EmanuelReducedConvection.__init__ = e_init

    orig_place = E.EmanuelReducedConvection._place_in_cell_by_mass

    def place(*a, **kw):
        _bump("conv_place_by_mass_calls")
        return orig_place(*a, **kw)

    E.EmanuelReducedConvection._place_in_cell_by_mass = (
        staticmethod(place)
        if isinstance(inspect.getattr_static(E.EmanuelReducedConvection, "_place_in_cell_by_mass"),
                      staticmethod)
        else place
    )  # fmt: skip

    orig_su = RG.stream_uniform

    def su(*a, **kw):
        _bump("rng_independent_stream_calls")
        return orig_su(*a, **kw)

    RG.stream_uniform = su

    orig_gen = RG.generate_batch_particles

    def gen(*a, **kw):
        if "rng" in opts and "rng_streams" not in kw and kw.get("run_seed") is not None:
            kw["rng_streams"] = "independent"
        _bump(f"release_batches_{kw.get('rng_streams', 'legacy')}")
        return orig_gen(*a, **kw)

    gen.__wrapped__ = orig_gen
    RG.generate_batch_particles = gen
    # Rebind references taken by `from lpdm.release_generator import ...` before now.
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if d and d.get("generate_batch_particles") is orig_gen:
            d["generate_batch_particles"] = gen


def pytest_configure(config):  # noqa: ARG001 (pytest hook)
    activate()


def activate() -> tuple[str, ...]:
    """Apply ``ALLON_OPTIONS`` in this process (pytest, or ``run`` below)."""

    opts = _options()
    split = _split()
    _STATE["options"] = opts
    _STATE["split"] = split
    _STATE["out"] = os.environ.get("ALLON_COUNTS", "")
    if split:
        _patch_split(split)
        from lpdm import config as C
        from lpdm.turbulence import HannaScheme

        s = C.SimulationConfig(start_time="2024-01-01T00:00:00Z", length_seconds=60, dt_seconds=60)
        kept = HannaScheme(step_splitting="advect_first").step_splitting
        if (
            s.step_splitting != split
            or HannaScheme().step_splitting != split
            or (kept != "advect_first")
        ):
            raise SystemExit(f"allon_plugin: step_splitting default not applied ({split})")
    if not opts:
        return opts
    _patch_config(opts)
    _patch_constructors(opts)
    # Self-check: configs built the usual ways have the options on.
    from lpdm import config as C

    s = C.SimulationConfig(start_time="2024-01-01T00:00:00Z", length_seconds=60, dt_seconds=60)
    t = C.TurbulenceConfig(scheme="hanna_1982", meander={"enabled": True})
    e = C.EmanuelConvectionConfig()
    got = {
        "rng": s.rng_streams == "independent",
        "half": t.drift_displacement == "half",
        "meander": t.meander.stationary_start is True,
        "conv": e.mass_consistent_layers is True,
    }
    off = C.TurbulenceConfig(
        scheme="hanna_1982", meander={"enabled": False}
    ).meander.stationary_start
    bad = [o for o in opts if not got[o]]
    if bad or off:
        raise SystemExit(f"allon_plugin: defaults not applied for {bad} (meander off: {off})")
    _STATE["selfcheck"] = got
    return opts


def pytest_report_header(config):  # noqa: ARG001
    opts = _STATE["options"]
    split = _STATE.get("split") or "unchanged"
    return (
        f"allon_plugin: options forced on as defaults: {', '.join(opts) or 'NONE'}; "
        f"step_splitting default: {split}"
    )


def pytest_runtest_setup(item):  # noqa: ARG001
    _STATE["start"] = Counter(_STATE["counts"])


def pytest_runtest_teardown(item):
    delta = Counter(_STATE["counts"])
    delta.subtract(_STATE["start"])
    row = _STATE["rows"].setdefault(item.nodeid, {"nodeid": item.nodeid, "outcome": {}})
    row["counts"] = {k: v for k, v in delta.items() if v}


def pytest_runtest_logreport(report):
    row = _STATE["rows"].setdefault(report.nodeid, {"nodeid": report.nodeid, "outcome": {}})
    row["outcome"][report.when] = report.outcome


def pytest_terminal_summary(terminalreporter):
    opts = _STATE["options"]
    split = _STATE.get("split")
    if not opts and not split:
        terminalreporter.write_line("allon_plugin: ALLON_OPTIONS unset: nothing forced")
        return
    rows = list(_STATE["rows"].values())
    if split:
        keys = (
            f"hanna_built_split_{split}",
            f"advection_legs_{split}",
            "half_leg_alphas_calls",
            "ground_after_advection_calls",
        )
        terminalreporter.write_line(
            "allon_plugin: step_splitting "
            + split
            + ": "
            + "; ".join(
                f"{k} in {sum(1 for r in rows if r.get('counts', {}).get(k, 0) > 0)} tests"
                for k in keys
            )
        )
    if _STATE["out"]:
        with open(_STATE["out"], "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    used = {
        "half": "substep_loops_half",
        "meander": "meander_start_particles",
        "conv": "conv_place_by_mass_calls",
        "rng": "rng_independent_stream_calls",
    }
    tot = _STATE["counts"]
    terminalreporter.write_sep("-", "allon_plugin: options active per test")
    for o in opts:
        n_tests = sum(1 for r in rows if r.get("counts", {}).get(used[o], 0) > 0)
        terminalreporter.write_line(
            f"{o}: used in {n_tests} of {len(rows)} tests; {used[o]} = {tot[used[o]]}"
        )
    terminalreporter.write_line(f"all counts: {dict(sorted(tot.items()))}")


def run_script(argv: list[str]) -> int:
    """``python allon_plugin.py run SCRIPT [ARGS]``: run a validation script (for example
    ``scripts/validation/reciprocity/run_hx.py``) with ``ALLON_OPTIONS`` applied, and print
    the option counts at the end (to ``ALLON_COUNTS`` as one JSON line too)."""

    import runpy

    opts = activate()
    script = argv[0]
    sys.argv = list(argv)
    sys.path.insert(0, str(os.path.dirname(os.path.abspath(script))))
    rc = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:  # the script's own exit status
        rc = int(e.code or 0) if not isinstance(e.code, str) else 1
    row = {"script": argv, "options": list(opts), "counts": dict(_STATE["counts"]), "rc": rc}
    print("allon_plugin counts: " + json.dumps(row), flush=True)
    if _STATE["out"]:
        with open(_STATE["out"], "a") as fh:
            fh.write(json.dumps(row) + "\n")
    return rc


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "run":
        raise SystemExit("usage: allon_plugin.py run SCRIPT [ARGS]")
    raise SystemExit(run_script(sys.argv[2:]))
