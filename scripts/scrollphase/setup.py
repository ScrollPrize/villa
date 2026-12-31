"""Compile the bundled cut and surface routines for the current platform."""

import sys

from setuptools import Extension, setup

flags = (
    ["/std:c++17", "/O2", "/fp:precise"]
    if sys.platform == "win32"
    else ["-std=c++17", "-O3", "-ffp-contract=off"]
)
setup(
    ext_modules=[
        Extension(
            "scrollphase._discharge",
            sources=[
                "src/scrollphase/discharge.cpp",
                "src/scrollphase/components.cpp",
                "src/scrollphase/prices.cpp",
                "src/scrollphase/spread.cpp",
                "src/scrollphase/mapct.cpp",
            ],
            language="c++",
            define_macros=[("SCROLLPHASE_PYEXT", "1")],
            extra_compile_args=flags,
        )
    ]
)
