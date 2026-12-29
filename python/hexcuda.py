"""CUDA C++ kernels compiled at run time for PyTorch tensors, without a CUDA toolkit.

PyTorch's wheel brings NVRTC, and the display driver the driver API, so ctypes is enough: `Module` compiles a
source with compile-time constants for the current GPU, caches the cubin on disk and loads it into PyTorch's CUDA
context; `Module.kernel(name)` launches on PyTorch's current stream, so launches are ordered with every other PyTorch
operation there and are recorded when that stream captures a CUDA graph.

A launch takes tensors (their data pointer), None (a null pointer), ints (C int) and floats (C float) in the kernel's
parameter order. Nothing checks them against the kernel's signature. The caller keeps the tensors alive until the launch is ordered: PyTorch's
allocator is stream-ordered, so freeing a tensor after launching on the same stream is safe.
"""
import ctypes as C
import functools
import hashlib
import os
from pathlib import Path
import sys
import threading

import torch

CACHE = Path(os.environ.get('HEXO_CUDA_CACHE', Path.home()/'.cache'/'hexo-cuda'))
OPTIONS = ('-std=c++17', '--use_fast_math')    # fast math: contracted FMAs, flushed denormals, approximate division


class CudaError(RuntimeError):
    pass


def _library(names, folders=()):
    for name in names:
        for folder in (*folders, None):
            try:
                path = str(Path(folder)/name) if folder else name
                return C.WinDLL(path) if os.name == 'nt' else C.CDLL(path)
            except OSError:
                pass
    raise CudaError(f'None of {names} could be loaded')


@functools.lru_cache(None)
def nvrtc():
    """The library beside PyTorch's own, or on Linux in the NVIDIA package that its wheel depends on."""
    torch_folder = Path(torch.__file__).parent
    folders = torch_folder/'lib', torch_folder.parent/'nvidia'/'cuda_nvrtc'/'lib'
    names = [p.name for folder in folders for p in sorted(folder.glob('nvrtc64_*_0.dll' if os.name == 'nt' else 'libnvrtc*.so*'))
             if '.alt.' not in p.name and 'builtins' not in p.name]
    lib = _library(names or ['libnvrtc.so'], folders)
    lib.nvrtcGetErrorString.restype = C.c_char_p
    return lib


@functools.lru_cache(None)
def driver():
    lib = _library(['nvcuda.dll'] if os.name == 'nt' else ['libcuda.so.1', 'libcuda.so'])
    lib.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_char_p]
    lib.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
    lib.cuFuncGetAttribute.argtypes = [C.POINTER(C.c_int), C.c_int, C.c_void_p]
    lib.cuDeviceGet.argtypes = [C.POINTER(C.c_int), C.c_int]
    lib.cuDevicePrimaryCtxRetain.argtypes = [C.POINTER(C.c_void_p), C.c_int]
    lib.cuCtxSetCurrent.argtypes = [C.c_void_p]
    lib.cuLaunchKernel.argtypes = [C.c_void_p]+[C.c_uint]*7+[C.c_void_p, C.c_void_p, C.c_void_p]
    lib.cuGetErrorName.argtypes = [C.c_int, C.POINTER(C.c_char_p)]
    return lib


def check(code, what):
    if code:
        name = C.c_char_p()
        driver().cuGetErrorName(code, C.byref(name))
        raise CudaError(f'{what}: {name.value.decode() if name.value else code}')


def compile_cubin(source, options):
    """The cubin of `source` for `options`; raises CudaError with the compiler log."""
    lib = nvrtc()
    program = C.c_void_p()
    if lib.nvrtcCreateProgram(C.byref(program), source.encode(), b'hexo.cu', 0, None, None):
        raise CudaError('NVRTC could not create a program')
    try:
        flags = (C.c_char_p*len(options))(*[o.encode() for o in options])
        code = lib.nvrtcCompileProgram(program, len(options), flags)
        size = C.c_size_t()
        if code:
            lib.nvrtcGetProgramLogSize(program, C.byref(size))
            log = C.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(program, log)
            raise CudaError(f'NVRTC: {lib.nvrtcGetErrorString(code).decode()}\n{log.value.decode(errors="replace")}')
        lib.nvrtcGetCUBINSize(program, C.byref(size))
        cubin = C.create_string_buffer(size.value)
        lib.nvrtcGetCUBIN(program, cubin)
        return cubin.raw
    finally:
        lib.nvrtcDestroyProgram(C.byref(program))


def cubin(source, architecture, constants):
    """`source` compiled with -D constants for an architecture such as 'sm_86', from the disk cache if possible. Touches no GPU."""
    options = (f'--gpu-architecture={architecture}', *OPTIONS,
               *(f'-D{k}={int(v) if isinstance(v, bool) else v}' for k, v in sorted(constants.items())))
    key = hashlib.sha256('\0'.join((source, *options, torch.version.cuda, sys.platform)).encode()).hexdigest()
    path = CACHE/f'{key}.cubin'
    if path.exists():
        return path.read_bytes()
    data = compile_cubin(source, options)
    CACHE.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f'{key}.{os.getpid()}.{threading.get_ident()}.tmp')
    pending.write_bytes(data)
    os.replace(pending, path)    # concurrent writers replace it with identical bytes
    return data


@functools.lru_cache(None)
def context(index):
    """PyTorch's CUDA context of device `index`: the device's primary context, retained until the process ends."""
    device, handle = C.c_int(), C.c_void_p()
    check(driver().cuDeviceGet(C.byref(device), index), 'cuDeviceGet')
    check(driver().cuDevicePrimaryCtxRetain(C.byref(handle), device), 'cuDevicePrimaryCtxRetain')
    return handle.value


_bound = threading.local()


def bind(handle):
    """Make a context current on this thread; autograd's worker threads start without one."""
    if getattr(_bound, 'context', None) != handle:
        check(driver().cuCtxSetCurrent(handle), 'cuCtxSetCurrent')
        _bound.context = handle


def launcher():
    """The address of the driver's cuLaunchKernel, for native code."""
    return C.cast(driver().cuLaunchKernel, C.c_void_p)


def parameters(args):
    """(C values, the array of pointers to them) of a launch's arguments; a C value passes as it is, so that later launches
    see what is assigned to it."""
    values = [C.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else C.c_void_p() if a is None else
              C.c_float(a) if isinstance(a, float) else C.c_int(a) if isinstance(a, int) else a for a in args]
    return values, (C.c_void_p*len(values))(*[C.addressof(v) for v in values])


class Kernel:
    """One loaded kernel: kernel(grid, block, *args, shared=dynamic shared memory bytes)."""

    def __init__(self, module, name):
        self.module, self.name = module, name
        self.handle = C.c_void_p()
        check(driver().cuModuleGetFunction(C.byref(self.handle), module.handle, name.encode()), f'kernel {name}')

    def attribute(self, number):
        value = C.c_int()
        check(driver().cuFuncGetAttribute(C.byref(value), number, self.handle), f'attribute of {self.name}')
        return value.value

    @property
    def stats(self):
        """{max_threads, shared, registers} of the compiled kernel (CUfunction_attribute 0, 1 and 4)."""
        return dict(max_threads=self.attribute(0), shared=self.attribute(1), registers=self.attribute(4))

    def __call__(self, grid, block, *args, shared=0):
        _, pointers = parameters(args)
        grid, block = (*grid, 1, 1)[:3], (*block, 1, 1)[:3]
        bind(self.module.context)
        stream = torch.cuda.current_stream(self.module.device).cuda_stream
        check(driver().cuLaunchKernel(self.handle, *grid, *block, shared, C.c_void_p(stream), pointers, None),
              f'launch of {self.name}{grid}{block}')


class Module:
    """`source` compiled with -D constants and loaded on `device`."""

    def __init__(self, source, device=None, **constants):
        torch.cuda.init()
        index = None if device is None else torch.device(device).index
        self.device = torch.device('cuda', torch.cuda.current_device() if index is None else index)
        self.constants = constants
        major, minor = torch.cuda.get_device_capability(self.device)
        data = cubin(source, f'sm_{major}{minor}', constants)
        self.context, self.handle, self.kernels = context(self.device.index), C.c_void_p(), {}
        bind(self.context)
        check(driver().cuModuleLoadData(C.byref(self.handle), data), 'cuModuleLoadData')

    def kernel(self, name):
        if name not in self.kernels:
            self.kernels[name] = Kernel(self, name)
        return self.kernels[name]
