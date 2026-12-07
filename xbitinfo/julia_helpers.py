"""Functions for initializing the Julia backend via `juliacall <https://github.com/JuliaPy/PythonCall.jl>`__.

Julia itself and the required Julia packages (``BitInformation.jl``, ``StatsBase.jl``)
are declared in ``juliapkg.json`` next to this file and installed automatically by
`juliapkg <https://github.com/JuliaPy/pyjuliapkg>`__ on first use.
"""

import importlib.util
import os

julia_installed = importlib.util.find_spec("juliacall") is not None

_jl = None


def get_julia():
    """Return the julia ``Main`` module with the xbitinfo wrapper functions loaded.

    Julia is started lazily on the first call, so that importing xbitinfo stays fast
    and does not require Julia unless ``implementation="julia"`` is requested.
    """
    global _jl
    if _jl is None:
        if not julia_installed:
            raise ImportError(
                'Please install juliacall (pip install "xbitinfo[julia]") or use implementation="python".'
            )
        from juliacall import Main as jl

        jl.seval("using BitInformation")
        jl.include(os.path.join(os.path.dirname(__file__), "bitinformation_wrapper.jl"))
        _jl = jl
    return _jl


def install():  # pragma: no cover
    """Install Julia and all Julia packages required by xbitinfo.

    This is optional: the installation also happens automatically on first use.
    """
    import juliapkg

    juliapkg.resolve(force=True, dry_run=False)
    get_julia()
    return True
