from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="noisetilt-cuda-whitening",
    packages=["whitening_cuda"],
    ext_modules=[
        CUDAExtension(
            name="whitening_cuda._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/whitening_cuda.cu",
            ],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
);
