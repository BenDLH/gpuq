"""The daemon's icon beside the clock, so that it doesn't run unseen: what it is
doing, a click to the queue's page, and a way to quit it.

Plain Win32 through ctypes, on a thread of its own with its own window and
message loop. The daemon works the same without it.
"""

import ctypes
import logging
import math
import struct
import sys
import threading
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from gpuq.store import Store, utc_now
from gpuq.timing import left_text

IDLE, RUNNING, PROBLEM = "idle", "running", "problem"
CLASS_NAME = "gpuq-tray"
REFRESH_MS = 2000
# There once the welcome has been shown, so it is shown one time only.
WELCOMED_FILENAME = "tray-welcomed"
WELCOME_TITLE = "gpuq is running"
WELCOME = ("It starts your queued GPU jobs in the background. Click its icon to see the queue. "
           "If Windows hid the icon behind the ^ arrow, drag it onto the taskbar to keep it in view.")
QUIT_QUESTION = ("Queued jobs won't start until gpuq runs again. A job that is running now carries on, "
                 "and gpuq takes it over when it is back.\n\n"
                 "It starts again at your next logon, or with: gpuq install")
TIP_LENGTH, LINE_LENGTH = 127, 60

log = logging.getLogger("gpuq")


# -- what it says -------------------------------------------------------------

@dataclass(frozen=True)
class View:
    look: str
    # The state in a few words each, for the tooltip and the top of the menu.
    lines: tuple[str, ...]

    @property
    def tip(self) -> str:
        return shortened("gpuq\n" + "\n".join(self.lines), TIP_LENGTH)


def shortened(text: str, length: int) -> str:
    return text if len(text) <= length else text[:length - 1] + "…"


def view(store: Store, status: dict, now: datetime | None = None) -> View:
    running, waiting = store.running(), store.waiting()
    card = status.get("card") or {}
    lines = []
    if card.get("tone") == "error":
        lines.append(shortened(f"{card['text']}: {card.get('detail') or 'no job starts'}", LINE_LENGTH))
    for job in running:
        left = left_text(job, now or utc_now())
        lines.append(f"Running: {shortened(job.label, LINE_LENGTH - 30)}" + (f", {left}" if left else ""))
    if waiting:
        lines.append(f"{len(waiting)} job{'s' * (len(waiting) != 1)} waiting")
        first = waiting[0]
        if not running and first.reason:
            lines.append(shortened(f"Next: {first.reason}", LINE_LENGTH))
    if not lines:
        lines.append("Nothing queued")
    look = PROBLEM if card.get("tone") == "error" else RUNNING if running else IDLE
    return View(look, tuple(lines))


# -- how it looks -------------------------------------------------------------

INK = (0x17, 0x12, 0x24)
TILES = {IDLE: (0xA6, 0xA7, 0xB0), RUNNING: (0xB7, 0x9C, 0xFF), PROBLEM: (0xF0, 0xB4, 0x4C)}
# Each pixel is the average of this many by this many.
SAMPLES = 8


def _inside(x: float, y: float, left: float, top: float, right: float, bottom: float, radius: float) -> bool:
    """Whether a point is in a rectangle with round corners."""
    if not (left <= x <= right and top <= y <= bottom):
        return False
    dx = max(left + radius - x, 0, x - (right - radius))
    dy = max(top + radius - y, 0, y - (bottom - radius))
    return dx * dx + dy * dy <= radius * radius


def _colour(x: float, y: float, look: str) -> tuple[int, int, int] | None:
    """The colour at a point of a 16 by 16 icon, a q on a tile; None outside it."""
    # Edges on whole pixels, which keeps them crisp at 16 pixels too.
    from_middle = math.hypot(x - 7.5, y - 7.5)
    if 2.5 <= from_middle <= 4.5 or (10 <= x <= 12 and 3 <= y <= 14):
        return INK
    return TILES[look] if _inside(x, y, 0, 0, 16, 16, 3.5) else None


def icon_image(look: str, size: int) -> bytes:
    """The icon as Windows keeps it in a file: a 32-bit bitmap, bottom row first, then an unused mask."""
    pixels = bytearray()
    step = 16 / size / SAMPLES
    for row in reversed(range(size)):
        for column in range(size):
            found = [colour for j in range(SAMPLES) for i in range(SAMPLES)
                     if (colour := _colour((column * SAMPLES + i + 0.5) * step,
                                           (row * SAMPLES + j + 0.5) * step, look))]
            red, green, blue = ((sum(part) // len(found) for part in zip(*found)) if found else (0, 0, 0))
            pixels += bytes((blue, green, red, 255 * len(found) // SAMPLES ** 2))
    mask = bytes((size + 31) // 32 * 4 * size)
    # The height counts the mask too.
    header = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, len(pixels) + len(mask), 0, 0, 0, 0)
    return header + bytes(pixels) + mask


# -- Windows ------------------------------------------------------------------

WM_DESTROY, WM_CLOSE, WM_TIMER, WM_NULL = 0x2, 0x10, 0x113, 0x0
WM_ICON, WM_STOP = 0x8001, 0x8002
# What the icon reports. These are the messages every Windows sends unasked.
# Version 4 of them (NIM_SETVERSION) is not to be relied on: Windows 11 build
# 26300 accepts the request and goes on sending these.
WM_LBUTTONUP, WM_LBUTTONDBLCLK, WM_RBUTTONUP, NIN_BALLOONUSERCLICK = 0x202, 0x203, 0x205, 0x405
NIM_ADD, NIM_MODIFY, NIM_DELETE = range(3)
NIF_MESSAGE, NIF_ICON, NIF_TIP, NIF_INFO = 0x1, 0x2, 0x4, 0x10
NIIF_USER = 0x4
MF_GRAYED, MF_SEPARATOR = 0x1, 0x800
TPM_RIGHTBUTTON, TPM_NONOTIFY, TPM_RETURNCMD = 0x2, 0x80, 0x100
MB_OKCANCEL, MB_ICONQUESTION, MB_SETFOREGROUND, IDOK = 0x1, 0x20, 0x10000, 1
SM_CXSMICON = 49
PER_MONITOR_AWARE_V2 = -4
OPEN, QUIT = 1, 2


class NotifyIconData(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD), ("hWnd", wintypes.HWND), ("uID", wintypes.UINT), ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT), ("hIcon", wintypes.HICON), ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD), ("dwStateMask", wintypes.DWORD), ("szInfo", wintypes.WCHAR * 256),
        ("uVersion", wintypes.UINT), ("szInfoTitle", wintypes.WCHAR * 64), ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", wintypes.HICON),
    ]


def _libraries():
    """user32, shell32 and kernel32 of our own, with the types a 64-bit handle needs."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    message = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
    for function, result, arguments in (
        (user32.DefWindowProcW, ctypes.c_ssize_t, message),
        (user32.PostMessageW, wintypes.BOOL, message),
        (user32.DispatchMessageW, ctypes.c_ssize_t, (ctypes.POINTER(wintypes.MSG),)),
        (user32.GetMessageW, ctypes.c_int, (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)),
        (user32.CreateWindowExW, wintypes.HWND, (
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, *[ctypes.c_int] * 4,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID)),
        (user32.DestroyWindow, wintypes.BOOL, (wintypes.HWND,)),
        (user32.FindWindowExW, wintypes.HWND, (wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR)),
        (user32.GetWindowThreadProcessId, wintypes.DWORD, (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))),
        (user32.SetTimer, ctypes.c_size_t, (wintypes.HWND, ctypes.c_size_t, wintypes.UINT, wintypes.LPVOID)),
        (user32.SetForegroundWindow, wintypes.BOOL, (wintypes.HWND,)),
        (user32.CreateIconFromResourceEx, wintypes.HICON, (
            ctypes.c_char_p, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD, ctypes.c_int, ctypes.c_int, wintypes.UINT)),
        (user32.DestroyIcon, wintypes.BOOL, (wintypes.HICON,)),
        (user32.CreatePopupMenu, wintypes.HMENU, ()),
        (user32.DestroyMenu, wintypes.BOOL, (wintypes.HMENU,)),
        (user32.AppendMenuW, wintypes.BOOL, (wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR)),
        (user32.SetMenuDefaultItem, wintypes.BOOL, (wintypes.HMENU, wintypes.UINT, wintypes.UINT)),
        (user32.TrackPopupMenu, ctypes.c_int, (
            wintypes.HMENU, wintypes.UINT, *[ctypes.c_int] * 3, wintypes.HWND, wintypes.LPVOID)),
        (user32.MessageBoxW, ctypes.c_int, (wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT)),
        (user32.UnregisterClassW, wintypes.BOOL, (wintypes.LPCWSTR, wintypes.HINSTANCE)),
        (shell32.Shell_NotifyIconW, wintypes.BOOL, (wintypes.DWORD, ctypes.POINTER(NotifyIconData))),
        (kernel32.GetModuleHandleW, wintypes.HMODULE, (wintypes.LPCWSTR,)),
    ):
        function.restype, function.argtypes = result, arguments
    return user32, shell32, kernel32


class Tray:
    """The icon, for as long as the daemon runs.

    look: what to show, asked every two seconds. open_page, quit: what a click
    and Quit do. home: where it notes that the welcome was shown.
    """

    def __init__(self, *, look: Callable[[], View], open_page: Callable[[], None], quit: Callable[[], None],
                 home: Path):
        self.look = look
        self.open_page = open_page
        self.quit = quit
        self.welcomed = home / WELCOMED_FILENAME
        self.window = None
        self.ready = threading.Event()
        self._view = View(IDLE, ("Starting",))
        # What the icon shows now, and at which size it is drawn.
        self._shown: tuple[View, int] | None = None
        self._icons: dict[tuple[str, int], int] = {}
        self._double_clicked = False
        self._thread = threading.Thread(target=self._run, name="gpuq-tray", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Takes the icon away. Without this it stays, dead, until the mouse passes over it."""
        self.ready.wait(timeout=5)
        if self.window:
            self._user32.PostMessageW(self.window, WM_STOP, 0, 0)
        self._thread.join(timeout=5)

    # -- its thread -------------------------------------------------------

    def _run(self) -> None:
        try:
            self._make_window()
        except Exception:
            log.exception("No tray icon")
            return
        finally:
            self.ready.set()
        message = wintypes.MSG()
        while self._user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            self._user32.DispatchMessageW(ctypes.byref(message))
        self.window = None
        for icon in self._icons.values():
            self._user32.DestroyIcon(icon)
        self._user32.UnregisterClassW(CLASS_NAME, self._module)

    def _make_window(self) -> None:
        self._user32, self._shell32, kernel32 = _libraries()
        user32 = self._user32
        try:
            # Sharp on a scaled display. For this thread alone.
            user32.SetThreadDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
            user32.SetThreadDpiAwarenessContext(PER_MONITOR_AWARE_V2)
        except AttributeError:
            pass
        procedure = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                       wintypes.LPARAM)

        class WindowClass(ctypes.Structure):
            _fields_ = [
                ("style", wintypes.UINT), ("lpfnWndProc", procedure), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR),
            ]

        self._module = kernel32.GetModuleHandleW(None)
        # Kept: Windows calls it for as long as the window lives.
        self._procedure = procedure(self._on_message)
        window_class = WindowClass(lpfnWndProc=self._procedure, hInstance=self._module, lpszClassName=CLASS_NAME)
        if not user32.RegisterClassW(ctypes.byref(window_class)):
            raise ctypes.WinError(ctypes.get_last_error())
        # Sent to every window when the taskbar starts, and starts again.
        self._taskbar_created = user32.RegisterWindowMessageW("TaskbarCreated")
        # Never shown. Not a message-only window, which gets no such broadcast.
        self.window = user32.CreateWindowExW(0, CLASS_NAME, "gpuq", 0, 0, 0, 0, 0, None, None, self._module, None)
        if not self.window:
            raise ctypes.WinError(ctypes.get_last_error())
        user32.SetTimer(self.window, 1, REFRESH_MS, None)
        # The first look, through the message loop, where one that fails is
        # only logged and the next is two seconds later.
        user32.PostMessageW(self.window, WM_TIMER, 1, 0)

    def _on_message(self, window, message, wparam, lparam):
        try:
            if message == WM_TIMER:
                self._refresh()
                return 0
            if message == WM_ICON:
                self._on_icon(lparam)
                return 0
            if message == WM_CLOSE:
                # `gpuq uninstall` asks this way.
                self.quit()
                return 0
            if message == WM_STOP:
                self._user32.DestroyWindow(window)
                return 0
            if message == WM_DESTROY:
                self._notify(NIM_DELETE)
                self._user32.PostQuitMessage(0)
                return 0
            if message == self._taskbar_created:
                self._shown = None
                self._refresh()
                return 0
        except Exception:
            log.exception("The tray icon failed")
            return 0
        return self._user32.DefWindowProcW(window, message, wparam, lparam)

    def _on_icon(self, event: int) -> None:
        if event == WM_LBUTTONDBLCLK:
            # The button comes up once more after this, for a page that is already opening.
            self._double_clicked = True
        elif event == WM_LBUTTONUP and self._double_clicked:
            self._double_clicked = False
        elif event in (WM_LBUTTONUP, NIN_BALLOONUSERCLICK):
            self.open_page()
        elif event == WM_RBUTTONUP:
            self._menu()

    # -- the icon ---------------------------------------------------------

    def _size(self) -> int:
        """The taskbar's icon size in pixels, which changes with the screen and its scaling."""
        user32 = self._user32
        try:
            dpi = user32.GetDpiForWindow(wintypes.HWND(user32.FindWindowExW(None, None, "Shell_TrayWnd", None)))
            size = user32.GetSystemMetricsForDpi(SM_CXSMICON, dpi) if dpi else 0
        except AttributeError:
            # Windows before 10.
            size = 0
        return size or user32.GetSystemMetrics(SM_CXSMICON) or 16

    def _icon(self, look: str, size: int) -> int:
        if (look, size) not in self._icons:
            image = icon_image(look, size)
            self._icons[look, size] = self._user32.CreateIconFromResourceEx(
                image, len(image), True, 0x30000, size, size, 0)
        return self._icons[look, size]

    def _notify(self, action: int, flags: int = 0, **fields) -> bool:
        data = NotifyIconData(cbSize=ctypes.sizeof(NotifyIconData), hWnd=self.window, uID=1, uFlags=flags, **fields)
        return bool(self._shell32.Shell_NotifyIconW(action, ctypes.byref(data)))

    def _refresh(self) -> None:
        self._view = self.look()
        size = self._size()
        if (self._view, size) == self._shown:
            return
        added = self._shown is not None
        shown = self._notify(
            NIM_MODIFY if added else NIM_ADD, NIF_MESSAGE | NIF_ICON | NIF_TIP,
            uCallbackMessage=WM_ICON, hIcon=self._icon(self._view.look, size), szTip=self._view.tip)
        if not shown:
            # No taskbar yet, as just after logon: added at a later look.
            self._shown = None
            return
        self._shown = self._view, size
        if not added:
            self._welcome()

    def _welcome(self) -> None:
        if self.welcomed.exists():
            return
        self.welcomed.touch()
        self._notify(NIM_MODIFY, NIF_INFO, szInfoTitle=WELCOME_TITLE, szInfo=WELCOME, dwInfoFlags=NIIF_USER)

    def _menu(self) -> None:
        user32 = self._user32
        mouse = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(mouse))
        menu = user32.CreatePopupMenu()
        try:
            for line in self._view.lines:
                # An & would underline the letter after it.
                user32.AppendMenuW(menu, MF_GRAYED, 0, line.replace("&", "&&"))
            user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            user32.AppendMenuW(menu, 0, OPEN, "Open the queue")
            user32.AppendMenuW(menu, 0, QUIT, "Quit gpuq…")
            user32.SetMenuDefaultItem(menu, OPEN, False)
            # Without these two the menu stays open when you click elsewhere.
            user32.SetForegroundWindow(self.window)
            chosen = user32.TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_NONOTIFY | TPM_RETURNCMD, mouse.x,
                                           mouse.y, 0, self.window, None)
            user32.PostMessageW(self.window, WM_NULL, 0, 0)
        finally:
            user32.DestroyMenu(menu)
        if chosen == OPEN:
            self.open_page()
        elif chosen == QUIT and user32.MessageBoxW(
                self.window, QUIT_QUESTION, "Quit gpuq?", MB_OKCANCEL | MB_ICONQUESTION | MB_SETFOREGROUND) == IDOK:
            self.quit()


def ask_to_quit(pid: int) -> bool:
    """Asks the daemon with this pid to stop by itself, through its icon's window; False when it has none."""
    if sys.platform != "win32":
        return False
    user32, _, _ = _libraries()
    window, owner = None, wintypes.DWORD()
    while window := user32.FindWindowExW(None, window, CLASS_NAME, None):
        user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == pid:
            return bool(user32.PostMessageW(window, WM_CLOSE, 0, 0))
    return False
