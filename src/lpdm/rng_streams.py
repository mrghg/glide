"""Independent random streams for a release's own draws (task RNGSTREAM).

Behind ``simulation.rng_streams`` (default ``"legacy"``, which changes nothing).

**Why.** In the legacy scheme release ``i`` of a seeded run draws its release
times (and, for ``kind: samples`` with a height range, its heights after them)
from a CPU ``torch.Generator`` seeded with ``seed + i``, and the run seeds
torch's default generators with ``seed`` (decision 0021). Both are MT19937, so
on the CPU release 0's generator and the default generator are the same stream:
the first draws from the default generator (Hanna's random start, decision 0037;
the placeholder's first step noise) reuse release 0's uniforms. torch's CPU
``randn`` makes element ``j`` and ``j + 8`` of each block of 16 from the
uniforms ``U_j`` (radius) and ``U_{j+8}`` (angle), so a particle's starting
``u'`` is a function of its own release time and of another particle's
(``u'_j**2 + u'_{j+8}**2 = -2 log(1 - U_j)`` exactly). The same seed + index
rule also makes release ``i`` of the run with seed ``s`` the same stream as
release 0 (and the default generator) of the run with seed ``s + i``, so
seeded runs with nearby seeds share draws. Details and measurements:
``dev/decisions/0039-independent-release-streams.md``.

**The independent scheme.** Each (release, purpose) pair gets its own stream,
derived from the run seed and the release's index only::

    numpy.random.PCG64(numpy.random.SeedSequence(entropy=run_seed,
                                                 spawn_key=(purpose_id, release_idx)))

with ``purpose_id`` 1 for release times and 2 for heights (0 is not used).
``SeedSequence`` hashes its whole input into the 128-bit PCG64 state, so
distinct ``(run_seed, purpose, release_idx)`` give distinct, unrelated streams
(a collision of two 128-bit states has probability of order ``M**2 / 2**128``
for ``M`` streams), and PCG64 is a different generator from torch's MT19937 and
Philox, so no stream starts in the state of torch's default generators.
torch's CPU generator could not be used per release in the same way: its
``manual_seed`` keeps only the low 32 bits of the seed (measured, torch 2.14),
so hashed seeds would collide with probability about ``M**2 / 2**33``.

Uniforms are made from the raw 64-bit outputs (the top 24 bits, times
``2**-24``), so the draws depend only on PCG64 and ``SeedSequence``, whose
streams numpy keeps fixed across versions, not on ``Generator`` methods, which
it does not promise to keep. This is not torch's arithmetic: torch's CPU
``uniform_`` for float32 takes the low 24 bits of a 32-bit word and scales in
double before the cast, so the two differ by one ulp in about 5% of draws
(measured by the PR #104 review, ``torch_uniform_bits.txt``). Nothing depends
on matching torch.

Spawn keys: every stream here is ``SeedSequence(entropy=run_seed,
spawn_key=(purpose, release_idx))``. ``SeedSequence(run_seed).spawn(k)[p]``
has spawn key ``(p,)`` and its own children ``(p, j)``, so code that later
spawns from the run seed would reproduce these streams for ``p`` = 1 or 2.
Any new use of the run seed with numpy must take a new purpose id from the
list below (never ``spawn`` on the bare run seed); the key layout cannot be
changed without changing seeded output.

What does not change: torch's default generators are still seeded with the run
seed, so the turbulence and convection noise and the random start are drawn as
before; a release's draws do not depend on the batch it is in or on its
companions; unseeded runs draw from the device's default generator as before.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

RngStreams = Literal["legacy", "independent"]

# spawn_key purpose ids; never reuse or renumber (that would change seeded output).
PURPOSE_RELEASE_TIME = 1
PURPOSE_RELEASE_HEIGHT = 2

_TOP24 = np.uint64(40)  # shift that keeps the top 24 of 64 bits


def release_stream(run_seed: int, release_idx: int, purpose: int) -> np.random.PCG64:
    """The PCG64 bit generator of one (release, purpose) for a seeded run."""

    if run_seed < 0 or release_idx < 0 or purpose <= 0:
        raise ValueError(
            f"run_seed, release_idx must be >= 0 and purpose > 0; got {run_seed}, "
            f"{release_idx}, {purpose}"
        )
    ss = np.random.SeedSequence(entropy=int(run_seed), spawn_key=(int(purpose), int(release_idx)))
    return np.random.PCG64(ss)


def stream_uniform(
    run_seed: int, release_idx: int, purpose: int, n: int, low: float, high: float
) -> torch.Tensor:
    """``n`` float32 uniforms from one (release, purpose) stream (CPU).

    ``u = (raw >> 40) * 2**-24`` in ``[0, 1)`` from the raw 64-bit outputs, then
    ``u * (high - low) + low`` in float32. The float32 rounding can return
    ``high`` itself (for ``u`` near 1), as torch's ``uniform_`` can; for a
    release duration of 1 to 86400 whole seconds with ``low = 0`` it never does
    (checked by the PR #104 review, ``uniform_edges.txt``)."""

    raw = release_stream(run_seed, release_idx, purpose).random_raw(int(n))
    u = torch.from_numpy((np.asarray(raw, dtype=np.uint64) >> _TOP24).astype(np.float32))
    u.mul_(2.0**-24)
    return u * (float(high) - float(low)) + float(low)
