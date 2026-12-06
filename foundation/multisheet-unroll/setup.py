from setuptools import Extension, setup


# These are C ABI libraries loaded by ctypes. Building them as extensions lets
# setuptools select the host toolchain and tag the wheel for its platform.
kernels = (
    "cleanscan_native",
    "numerotation_native",
    "aplatir_native",
    "multifeuilles_native",
)

setup(
    ext_modules=[
        Extension(
            f"vesuvius_lasagna._{name}",
            sources=[f"native/{name}.cpp"],
            depends=["native/core_utils.hpp"],
            language="c++",
            extra_compile_args=["-std=c++17", "-O3", "-fno-fast-math", "-pthread", "-g0"],
            extra_link_args=["-pthread", "-g0"],
        )
        for name in kernels
    ]
)
