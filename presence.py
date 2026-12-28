"""What Windows knows: time since the last input, and whether the session is locked."""
import ctypes
from ctypes import wintypes

_user32, _kernel32, _wts = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32"), ctypes.WinDLL("wtsapi32")
_wts.WTSQuerySessionInformationW.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_int,
                                             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD)]
_wts.WTSFreeMemory.argtypes = [ctypes.c_void_p]


class _LastInput(ctypes.Structure):
    _fields_ = [("size", wintypes.UINT), ("time", wintypes.DWORD)]


def idle_seconds():
    info = _LastInput(ctypes.sizeof(_LastInput), 0)
    if not _user32.GetLastInputInfo(ctypes.byref(info)):
        return 0.0  # unknown counts as active, so nothing happens
    return ((_kernel32.GetTickCount() - info.time) & 0xFFFFFFFF) / 1000  # survives the 49-day rollover


def locked():
    """True if this Windows session is locked, or if we can't find out."""
    buffer, size = ctypes.c_void_p(), wintypes.DWORD()
    if not _wts.WTSQuerySessionInformationW(None, 0xFFFFFFFF, 25, ctypes.byref(buffer), ctypes.byref(size)):
        return True
    try:
        # WTSINFOEXW: level, padding, session id, state, flags (0 = locked, 1 = unlocked)
        return ctypes.cast(buffer, ctypes.POINTER(ctypes.c_int32))[4] != 1
    finally:
        _wts.WTSFreeMemory(buffer)
