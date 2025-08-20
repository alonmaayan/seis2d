#include <pybind11/pybind11.h>
namespace py = pybind11;

// Dummy run function for now
py::object run(py::object cfg) {
    // Would call C++ core, write results, return handle
    return py::none();
}

PYBIND11_MODULE(_seis2d, m) {
    m.def("run", &run, "Run the 2D elastic simulation");
}
