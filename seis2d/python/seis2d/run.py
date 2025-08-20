from . import _seis2d

def run(cfg):
    # Calls C++ core via pybind11
    return _seis2d.run(cfg)
