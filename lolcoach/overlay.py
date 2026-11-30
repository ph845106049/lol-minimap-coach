"""独立、无额外依赖的 Win32 文字悬浮窗口及离线卡片渲染。

只用标准库 ``ctypes`` + Win32/GDI；不读取或写入其他进程，不模拟输入。
离线 CI/无桌面环境可只使用 :func:`render_card` 生成同样的提示卡片。
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

DEFAULTS = {
    "position": "top-right",       # top-left/top-right/bottom-left/bottom-right/custom
    "x": 40,
    "y": 40,
    "margin": 28,
    "width": 560,
    "opacity": 0.88,
    "font_size": 22,
    "duration_ms": 5000,
    "font_family": "Microsoft YaHei UI",
}


def normalize_config(cfg: Optional[dict] = None) -> dict:
    source = (cfg or {}).get("overlay", cfg or {})
    out = dict(DEFAULTS)
    out.update(source or {})
    out["position"] = str(out["position"])
    if out["position"] not in {"top-left", "top-right", "bottom-left", "bottom-right", "custom"}:
        out["position"] = DEFAULTS["position"]
    out["width"] = max(320, min(1200, int(out["width"])))
    out["font_size"] = max(12, min(48, int(out["font_size"])))
    out["opacity"] = max(0.25, min(1.0, float(out["opacity"])))
    out["duration_ms"] = max(500, min(30000, int(out["duration_ms"])))
    out["margin"] = max(0, min(300, int(out["margin"])))
    out["x"], out["y"] = int(out["x"]), int(out["y"])
    return out


def card_size(cfg: Optional[dict] = None) -> tuple[int, int]:
    o = normalize_config(cfg)
    fs = o["font_size"]
    # 标题 + 四行正文，与 _paint 的排版保持一致。
    return o["width"], int(30 + (fs + 5) * 1.6 + 4 * fs * 1.65)


# ------------------------------------------------------------------ Win32/GDI
if ctypes.sizeof(ctypes.c_void_p) == 8:
    _LONG_PTR = ctypes.c_longlong
else:
    _LONG_PTR = ctypes.c_long

user32 = ctypes.WinDLL("user32", use_last_error=True) if hasattr(ctypes, "WinDLL") else None
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True) if hasattr(ctypes, "WinDLL") else None

if user32 is not None:
    # Python 自带的 ctypes.wintypes 并未覆盖全部 Win32 类型，显式补齐，
    # 尤其是 64 位句柄/返回值不能落到默认的 32 位 int。
    LRESULT = _LONG_PTR
    HGDIOBJ = wintypes.HANDLE
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT,
                                 wintypes.WPARAM, wintypes.LPARAM)

    class RECT(ctypes.Structure):
        _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                    ("right", wintypes.LONG), ("bottom", wintypes.LONG)]

    class POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class MSG(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("message", wintypes.UINT),
                    ("wParam", wintypes.WPARAM), ("lParam", wintypes.LPARAM),
                    ("time", wintypes.DWORD), ("pt", POINT)]

    class PAINTSTRUCT(ctypes.Structure):
        _fields_ = [("hdc", wintypes.HDC), ("fErase", wintypes.BOOL),
                    ("rcPaint", RECT), ("fRestore", wintypes.BOOL),
                    ("fIncUpdate", wintypes.BOOL), ("rgbReserved", ctypes.c_byte * 32)]

    class WNDCLASSW(ctypes.Structure):
        _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
                    ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                    ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                    ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                    ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                    ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                    ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                    ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                    ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                    ("biClrImportant", wintypes.DWORD)]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    def _proto(dll, name, result, args):
        fn = getattr(dll, name)
        fn.restype = result
        fn.argtypes = args
        return fn

    CreateWindowExW = _proto(user32, "CreateWindowExW", wintypes.HWND,
        [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND,
         wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID])
    DefWindowProcW = _proto(user32, "DefWindowProcW", LRESULT,
        [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM])
    DestroyWindow = _proto(user32, "DestroyWindow", wintypes.BOOL, [wintypes.HWND])
    ShowWindow = _proto(user32, "ShowWindow", wintypes.BOOL, [wintypes.HWND, ctypes.c_int])
    UpdateWindow = _proto(user32, "UpdateWindow", wintypes.BOOL, [wintypes.HWND])
    InvalidateRect = _proto(user32, "InvalidateRect", wintypes.BOOL,
        [wintypes.HWND, ctypes.POINTER(RECT), wintypes.BOOL])
    SetWindowPos = _proto(user32, "SetWindowPos", wintypes.BOOL,
        [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
         ctypes.c_int, wintypes.UINT])
    SetLayeredWindowAttributes = _proto(user32, "SetLayeredWindowAttributes", wintypes.BOOL,
        [wintypes.HWND, wintypes.DWORD, ctypes.c_byte, wintypes.DWORD])
    BeginPaint = _proto(user32, "BeginPaint", wintypes.HDC,
        [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)])
    EndPaint = _proto(user32, "EndPaint", wintypes.BOOL,
        [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)])
    PeekMessageW = _proto(user32, "PeekMessageW", wintypes.BOOL,
        [ctypes.POINTER(MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT])
    TranslateMessage = _proto(user32, "TranslateMessage", wintypes.BOOL, [ctypes.POINTER(MSG)])
    DispatchMessageW = _proto(user32, "DispatchMessageW", LRESULT, [ctypes.POINTER(MSG)])
    GetClientRect = _proto(user32, "GetClientRect", wintypes.BOOL,
        [wintypes.HWND, ctypes.POINTER(RECT)])
    SystemParametersInfoW = _proto(user32, "SystemParametersInfoW", wintypes.BOOL,
        [wintypes.UINT, wintypes.UINT, ctypes.POINTER(RECT), wintypes.UINT])
    PrintWindow = _proto(user32, "PrintWindow", wintypes.BOOL,
        [wintypes.HWND, wintypes.HDC, wintypes.UINT])
    GetDC = _proto(user32, "GetDC", wintypes.HDC, [wintypes.HWND])
    ReleaseDC = _proto(user32, "ReleaseDC", ctypes.c_int,
        [wintypes.HWND, wintypes.HDC])
    GetSystemMetrics = _proto(user32, "GetSystemMetrics", ctypes.c_int,
        [ctypes.c_int])
    BitBlt = _proto(gdi32, "BitBlt", wintypes.BOOL,
        [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
         wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD])

    RegisterClassW = _proto(user32, "RegisterClassW", wintypes.WORD, [ctypes.POINTER(WNDCLASSW)])
    GetModuleHandleW = _proto(ctypes.WinDLL("kernel32", use_last_error=True),
        "GetModuleHandleW", wintypes.HMODULE, [wintypes.LPCWSTR])
    CreateCompatibleDC = _proto(gdi32, "CreateCompatibleDC", wintypes.HDC, [wintypes.HDC])
    DeleteDC = _proto(gdi32, "DeleteDC", wintypes.BOOL, [wintypes.HDC])
    DeleteObject = _proto(gdi32, "DeleteObject", wintypes.BOOL, [HGDIOBJ])
    SelectObject = _proto(gdi32, "SelectObject", HGDIOBJ,
        [wintypes.HDC, HGDIOBJ])
    CreateSolidBrush = _proto(gdi32, "CreateSolidBrush", wintypes.HBRUSH, [wintypes.DWORD])
    FillRect = _proto(user32, "FillRect", ctypes.c_int,
        [wintypes.HDC, ctypes.POINTER(RECT), wintypes.HBRUSH])
    RoundRect = _proto(gdi32, "RoundRect", wintypes.BOOL,
        [wintypes.HDC] + [ctypes.c_int] * 6)
    CreatePen = _proto(gdi32, "CreatePen", HGDIOBJ,
        [ctypes.c_int, ctypes.c_int, wintypes.DWORD])
    CreateFontW = _proto(gdi32, "CreateFontW", HGDIOBJ,
        [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
         wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
         wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR])
    SetBkMode = _proto(gdi32, "SetBkMode", ctypes.c_int, [wintypes.HDC, ctypes.c_int])
    SetTextColor = _proto(gdi32, "SetTextColor", wintypes.DWORD,
        [wintypes.HDC, wintypes.DWORD])
    DrawTextW = _proto(user32, "DrawTextW", ctypes.c_int,
        [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(RECT), wintypes.UINT])
    CreateDIBSection = _proto(gdi32, "CreateDIBSection", HGDIOBJ,
        [wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
         ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD])
    GdiFlush = _proto(gdi32, "GdiFlush", wintypes.BOOL, [])

    def _rgb(r: int, g: int, b: int) -> int:
        return int(r) | (int(g) << 8) | (int(b) << 16)

    def _font(size: int, family: str, bold: bool = False):
        return CreateFontW(-int(size), 0, 0, 0, 700 if bold else 500,
                           0, 0, 0, 1, 0, 0, 5, 0, family)

    def _draw_line(hdc, text: str, rect: RECT, font, color: int) -> None:
        old = SelectObject(hdc, font)
        SetTextColor(hdc, color)
        DrawTextW(hdc, text, -1, ctypes.byref(rect), 0x20 | 0x04 | 0x800)
        SelectObject(hdc, old)

    def _paint(hdc, rect: RECT, hint: dict, cfg: dict) -> None:
        fs = cfg["font_size"]
        black = CreateSolidBrush(_rgb(0, 0, 0))
        FillRect(hdc, ctypes.byref(rect), black)
        DeleteObject(black)
        pen = CreatePen(0, 1, _rgb(75, 88, 105))
        brush = CreateSolidBrush(_rgb(22, 28, 38))
        old_pen, old_brush = SelectObject(hdc, pen), SelectObject(hdc, brush)
        RoundRect(hdc, 1, 1, rect.right - 1, rect.bottom - 1, 18, 18)
        SelectObject(hdc, old_pen); SelectObject(hdc, old_brush)
        DeleteObject(pen); DeleteObject(brush)
        SetBkMode(hdc, 1)  # TRANSPARENT
        title_font = _font(fs + 5, cfg["font_family"], True)
        body_font = _font(fs, cfg["font_family"], False)
        small_font = _font(max(12, fs - 2), cfg["font_family"], False)
        x, y, w = 18, 10, rect.right - 36
        line_h = int(fs * 1.65)
        lines = hint.get("lines") or [hint.get("text", "")]
        for i, text in enumerate(lines[:5]):
            is_title = i == 0
            h = int((fs + 5) * 1.6) if is_title else line_h
            rr = RECT(x, y, x + w, y + h)
            if is_title:
                font, color = title_font, _rgb(255, 202, 76)
            elif i == 3:
                font, color = body_font, _rgb(100, 220, 255)
            elif i == 4:
                font, color = small_font, _rgb(178, 188, 200)
            else:
                font, color = body_font, _rgb(240, 244, 248)
            _draw_line(hdc, str(text), rr, font, color)
            y += h
        for font in (title_font, body_font, small_font):
            DeleteObject(font)

    def _dib(width: int, height: int):
        hdc = CreateCompatibleDC(None)
        if not hdc:
            raise ctypes.WinError(ctypes.get_last_error())
        info = BITMAPINFO()
        info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height  # top-down
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        bits = ctypes.c_void_p()
        bmp = CreateDIBSection(hdc, ctypes.byref(info), 0, ctypes.byref(bits), None, 0)
        if not bmp:
            DeleteDC(hdc)
            raise ctypes.WinError(ctypes.get_last_error())
        old = SelectObject(hdc, bmp)
        return hdc, bmp, old, bits

    def _read_dib(hdc, bmp, old, bits, width: int, height: int, opacity: float) -> np.ndarray:
        GdiFlush()
        raw = ctypes.string_at(bits, width * height * 4)
        img = np.frombuffer(raw, np.uint8).reshape(height, width, 4).copy()
        SelectObject(hdc, old)
        DeleteObject(bmp)
        DeleteDC(hdc)
        # 黑色是色键背景；其余区域使用配置的整体不透明度。
        alpha = np.where(np.any(img[:, :, :3] != 0, axis=2), int(255 * opacity), 0)
        img[:, :, 3] = alpha.astype(np.uint8)
        return img

    _ACTIVE = None
    _CLASS_NAME = "LolMinimapTextHintWindow"
    _CLASS_REGISTERED = False

    def _wnd_proc(hwnd, msg, wparam, lparam):
        if msg == 0x000F and _ACTIVE is not None and hwnd == _ACTIVE.hwnd:  # WM_PAINT
            ps = PAINTSTRUCT()
            hdc = BeginPaint(hwnd, ctypes.byref(ps))
            if _ACTIVE.hint is not None:
                _paint(hdc, ps.rcPaint, _ACTIVE.hint, _ACTIVE.cfg)
            EndPaint(hwnd, ctypes.byref(ps))
            return 0
        if msg == 0x0014:  # WM_ERASEBKGND
            return 1
        return DefWindowProcW(hwnd, msg, wparam, lparam)

    _WNDPROC_REF = WNDPROC(_wnd_proc)

    class FloatingHintWindow:
        """置顶、透明、点击穿透、不抢焦点的文字窗口。"""

        def __init__(self, cfg: Optional[dict] = None):
            global _ACTIVE, _CLASS_REGISTERED
            self.cfg = normalize_config(cfg)
            self.hwnd = None
            self.hint = None
            self.expires_at = 0.0
            self.visible = False
            self.shown_at = 0.0            # 最近一次 show 的 wall 时刻
            self.hidden_at = 0.0           # 最近一次到期隐藏（非 show 覆盖）
            self.show_count = 0
            self.expire_count = 0          # 因到期而隐藏的次数
            self._proc = _WNDPROC_REF
            hinstance = GetModuleHandleW(None)
            if not _CLASS_REGISTERED:
                wc = WNDCLASSW()
                wc.lpfnWndProc = self._proc
                wc.hInstance = hinstance
                wc.lpszClassName = _CLASS_NAME
                if not RegisterClassW(ctypes.byref(wc)):
                    err = ctypes.get_last_error()
                    if err != 1410:  # ERROR_CLASS_ALREADY_EXISTS
                        raise ctypes.WinError(err)
                _CLASS_REGISTERED = True
            width, height = card_size(self.cfg)
            self.hwnd = CreateWindowExW(
                0x00080000 | 0x00000008 | 0x00000080 | 0x08000000 | 0x00000020,
                _CLASS_NAME, "LoL 小地图文字提示", 0x80000000,
                0, 0, width, height, None, None, hinstance, None)
            if not self.hwnd:
                raise ctypes.WinError(ctypes.get_last_error())
            _ACTIVE = self
            SetLayeredWindowAttributes(self.hwnd, 0, int(255 * self.cfg["opacity"]), 0x1 | 0x2)

        def _xy(self, width: int, height: int) -> tuple[int, int]:
            o = self.cfg
            work = RECT()
            if not SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0):
                work = RECT(0, 0, 1920, 1080)
            m = o["margin"]
            pos = o["position"]
            if pos == "custom":
                return o["x"], o["y"]
            x = work.left + m if pos.endswith("left") else work.right - width - m
            y = work.top + m if pos.startswith("top") else work.bottom - height - m
            return int(x), int(y)

        def show(self, hint: dict) -> None:
            self.hint = hint
            width, height = card_size(self.cfg)
            x, y = self._xy(width, height)
            SetWindowPos(self.hwnd, None, x, y, width, height, 0x0010 | 0x0020)
            ShowWindow(self.hwnd, 4)  # SW_SHOWNOACTIVATE
            InvalidateRect(self.hwnd, None, True)
            UpdateWindow(self.hwnd)
            self.visible = True
            self.show_count += 1
            self.shown_at = time.monotonic()
            self.expires_at = time.monotonic() + self.cfg["duration_ms"] / 1000.0
            self.poll()

        def poll(self) -> None:
            """泵消息 + 到期检查。必须被持续调用（每帧），否则提示永不关闭。"""
            msg = MSG()
            while PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                TranslateMessage(ctypes.byref(msg))
                DispatchMessageW(ctypes.byref(msg))
            if self.visible and time.monotonic() >= self.expires_at:
                self.hide()
                self.expire_count += 1

        def hide(self) -> None:
            if self.hwnd:
                ShowWindow(self.hwnd, 0)
            self.visible = False
            self.hidden_at = time.monotonic()

        def capture(self) -> Optional[np.ndarray]:
            """用 PrintWindow 捕获真实窗口内容，不是重绘的演示图。"""
            if not self.visible:
                return None
            self.poll()
            width, height = card_size(self.cfg)
            hdc, bmp, old, bits = _dib(width, height)
            ok = PrintWindow(self.hwnd, hdc, 0x00000002)  # PW_RENDERFULLCONTENT
            if not ok:
                SelectObject(hdc, old); DeleteObject(bmp); DeleteDC(hdc)
                return None
            return _read_dib(hdc, bmp, old, bits, width, height, self.cfg["opacity"])

        def close(self) -> None:
            global _ACTIVE
            if self.hwnd:
                DestroyWindow(self.hwnd)
                self.hwnd = None
            self.visible = False
            if _ACTIVE is self:
                _ACTIVE = None


def render_card(hint: dict, cfg: Optional[dict] = None) -> np.ndarray:
    """离屏渲染与真实窗口相同的提示卡片，返回 BGRA。"""
    if user32 is None:
        raise RuntimeError("仅 Windows 支持原生中文悬浮窗口")
    o = normalize_config(cfg)
    width, height = card_size(o)
    hdc, bmp, old, bits = _dib(width, height)
    _paint(hdc, RECT(0, 0, width, height), hint, o)
    return _read_dib(hdc, bmp, old, bits, width, height, o["opacity"])


def grab_desktop(region: Optional[tuple[int, int, int, int]] = None) -> np.ndarray:
    """只读抓一帧桌面像素，返回 BGR。

    仅用 GDI ``BitBlt`` 复制屏幕位图；不打开、不注入、不读写任何其他进程，
    不发送任何输入事件。``region`` 为 ``(x, y, w, h)``，省略则抓整屏。
    """
    if user32 is None:
        raise RuntimeError("仅 Windows 支持桌面像素抓取")
    if region is None:
        x, y = 0, 0
        w = int(GetSystemMetrics(0))   # SM_CXSCREEN
        h = int(GetSystemMetrics(1))   # SM_CYSCREEN
    else:
        x, y, w, h = (int(v) for v in region)
    w, h = max(1, w), max(1, h)
    screen_dc = GetDC(None)
    if not screen_dc:
        raise ctypes.WinError(ctypes.get_last_error())
    mem_dc, bmp, old, bits = _dib(w, h)
    try:
        # SRCCOPY | CAPTUREBLT，包含分层窗口（本工具的透明提示窗）
        ok = BitBlt(mem_dc, 0, 0, w, h, screen_dc, x, y, 0x00CC0020 | 0x40000000)
        GdiFlush()
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
        raw = ctypes.string_at(bits, w * h * 4)
        img = np.frombuffer(raw, np.uint8).reshape(h, w, 4).copy()
    finally:
        SelectObject(mem_dc, old)
        DeleteObject(bmp)
        DeleteDC(mem_dc)
        ReleaseDC(None, screen_dc)
    return img[:, :, :3].copy()


def save_card(path: str | Path, hint: dict, cfg: Optional[dict] = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(p), render_card(hint, cfg)):
        raise RuntimeError(f"提示卡片写入失败: {p}")
    return p


def composite(frame: np.ndarray, hint: dict, cfg: Optional[dict] = None) -> np.ndarray:
    """把卡片合成到录像帧，供离线复核；不是另一套提示文案。"""
    o = normalize_config(cfg)
    card = render_card(hint, o)
    h, w = frame.shape[:2]
    ch, cw = card.shape[:2]
    scale = min(1.0, (w - 20) / max(1, cw))
    if scale < 1.0:
        card = cv2.resize(card, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA)
        ch, cw = card.shape[:2]
    m = min(o["margin"], max(0, w - cw), max(0, h - ch))
    pos = o["position"]
    x = m if pos.endswith("left") or pos == "custom" else w - cw - m
    y = m if pos.startswith("top") or pos == "custom" else h - ch - m
    out = frame.copy()
    roi = out[y:y + ch, x:x + cw]
    a = card[:, :, 3:4].astype(np.float32) / 255.0
    out[y:y + ch, x:x + cw] = (card[:, :, :3] * a + roi * (1.0 - a)).astype(np.uint8)
    return out
