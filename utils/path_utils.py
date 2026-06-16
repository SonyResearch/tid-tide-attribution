"""Path fallback for the Dart setup.

Inputs (data, pre-dirs, checkpoints, samples) may live on a shared read-only
mount while a run writes outputs to its own run-local mount. If a path is not
found at its primary location, fall back to the shared mount by re-rooting at
the 'pointer_to' segment, e.g.

    pointer_to/data/cifar10/  (missing)
        -> /mnt/dart-tda-interns/shared/pointer_to/data/cifar10/

This is existence-gated, so on systems where the primary path exists (e.g. the
SLURM cluster) it is a no-op.
"""

import os

DART_SHARED_ROOT = "/mnt/dart-tda-interns/shared/pointer_to"


def resolve_pointer_to(path, verbose=True):
    """Return `path` if it exists, else the shared-mount fallback, else `path`.

    The fallback re-roots everything from the first 'pointer_to' segment onto
    DART_SHARED_ROOT. Never raises; if nothing exists the original path is
    returned so the caller's own error surfaces normally.
    """
    if path is None:
        return path
    p = str(path)
    if os.path.exists(p):
        return path
    marker = "pointer_to"
    if marker in p:
        suffix = p[p.index(marker) + len(marker):].lstrip("/")
        candidate = os.path.join(DART_SHARED_ROOT, suffix)
        if os.path.exists(candidate):
            if verbose:
                print(f"[path fallback] {p} not found; using {candidate}")
            return candidate
    return path
