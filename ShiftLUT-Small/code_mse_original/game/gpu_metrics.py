"""NVML device measurements; energy counters are converted from mJ to J."""
import ctypes as C


class Memory(C.Structure):
    _fields_ = [('total', C.c_ulonglong), ('free', C.c_ulonglong), ('used', C.c_ulonglong)]


class Utilization(C.Structure):
    _fields_ = [('gpu', C.c_uint), ('memory', C.c_uint)]


class Nvml:
    def __init__(self, indices):
        self.lib = C.CDLL('libnvidia-ml.so.1')
        self._check(self.lib.nvmlInit_v2())
        self.handles = {}
        for index in indices:
            handle = C.c_void_p()
            self._check(self.lib.nvmlDeviceGetHandleByIndex_v2(C.c_uint(index), C.byref(handle)))
            self.handles[index] = handle

    @staticmethod
    def _check(code):
        if code != 0:
            raise RuntimeError(f'NVML returned error {code}')

    def snapshot(self, index):
        handle = self.handles[index]
        power, energy = C.c_uint(), C.c_ulonglong()
        memory, utilization = Memory(), Utilization()
        self._check(self.lib.nvmlDeviceGetPowerUsage(handle, C.byref(power)))
        self._check(self.lib.nvmlDeviceGetMemoryInfo(handle, C.byref(memory)))
        self._check(self.lib.nvmlDeviceGetUtilizationRates(handle, C.byref(utilization)))
        try:
            energy_code = self.lib.nvmlDeviceGetTotalEnergyConsumption(handle, C.byref(energy))
        except AttributeError:
            energy_code = -1
        return {'power_w': power.value / 1000, 'total_energy_j': energy.value / 1000 if energy_code == 0 else None,
                'memory_used_mib': memory.used / 1048576, 'gpu_util_pct': utilization.gpu,
                'memory_util_pct': utilization.memory}

    def close(self):
        self.lib.nvmlShutdown()
