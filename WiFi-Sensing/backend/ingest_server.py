import asyncio
import glob
import json
import struct
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import serial
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

SYNC_BYTES = b"\xaa\x55\xaa\x55"
HEADER_FMT = "<IqbbBH"  # seq_num(u32), rx_us(i64), rssi(i8), noise(i8), ch(u8), csi_len(u16)
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def autodetect_serial_port() -> str:
    candidates = sorted(
        glob.glob("/dev/cu.usbmodem*")
        + glob.glob("/dev/cu.usbserial*")
        + glob.glob("/dev/ttyUSB*")
        + glob.glob("/dev/ttyACM*")
    )
    if not candidates:
        raise RuntimeError("No USB serial device found. Connect RX ESP32 and retry.")
    return candidates[0]


class SerialCSIBridge:
    def __init__(self, port: Optional[str] = None, baud: int = 921600):
        self.port = port or autodetect_serial_port()
        self.baud = baud
        self.ser: Optional[serial.Serial] = None
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.clients: set[WebSocket] = set()
        self.write_lock = threading.Lock()

        # Telemetry metrics
        self.last_rx_us: Optional[int] = None
        self.last_seq: Optional[int] = None
        self.dt_history_ms: deque[float] = deque(maxlen=200)
        self.total_frames = 0
        self.dropped_frames = 0
        self.crc_errors = 0

    def start(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.ser = serial.Serial(self.port, self.baud, timeout=0.1)
        self.ser.reset_input_buffer()
        self.running = True
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.ser and self.ser.is_open:
            self.ser.close()

    def send_command(self, cmd: str):
        if self.ser and self.ser.is_open:
            with self.write_lock:
                self.ser.write(f"{cmd.strip()}\n".encode("ascii"))
                self.ser.flush()

    def _read_exact(self, n: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < n and self.running:
            chunk = self.ser.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
        return bytes(buf) if len(buf) == n else None

    def _sync_stream(self) -> bool:
        window = bytearray()
        while self.running:
            b = self.ser.read(1)
            if not b:
                continue
            window.extend(b)
            if len(window) > 4:
                window.pop(0)
            if bytes(window) == SYNC_BYTES:
                return True
        return False

    def _read_loop(self):
        while self.running:
            if not self._sync_stream():
                break

            hdr_bytes = self._read_exact(HEADER_SIZE)
            if not hdr_bytes:
                continue

            seq_num, rx_us, rssi, noise_floor, channel, csi_len = struct.unpack(HEADER_FMT, hdr_bytes)
            if csi_len == 0 or csi_len > 512:
                continue

            payload = self._read_exact(csi_len)
            crc_bytes = self._read_exact(2)
            if not payload or not crc_bytes:
                continue

            (expected_crc,) = struct.unpack("<H", crc_bytes)
            if crc16_ccitt(hdr_bytes + payload) != expected_crc:
                self.crc_errors += 1
                continue

            # Espressif CSI buffer layout: [imag_0, real_0, imag_1, real_1, ...]
            iq = np.frombuffer(payload, dtype=np.int8).astype(np.float32)
            imag = iq[0::2]
            real = iq[1::2]
            amplitudes = np.hypot(real, imag)
            phases = np.arctan2(imag, real)

            # Timing & drop diagnostics
            if self.last_rx_us is not None:
                dt_ms = (rx_us - self.last_rx_us) / 1000.0
                if 0 < dt_ms < 1000:
                    self.dt_history_ms.append(dt_ms)
            self.last_rx_us = rx_us

            if self.last_seq is not None and seq_num > self.last_seq + 1:
                self.dropped_frames += seq_num - self.last_seq - 1
            self.last_seq = seq_num
            self.total_frames += 1

            mean_dt = float(np.mean(self.dt_history_ms)) if self.dt_history_ms else 0.0
            jitter_ms = float(np.std(self.dt_history_ms)) if self.dt_history_ms else 0.0

            frame_msg = {
                "seq": seq_num,
                "rx_us": rx_us,
                "rssi": rssi,
                "noise_floor": noise_floor,
                "channel": channel,
                "num_subcarriers": int(len(amplitudes)),
                "amplitude": np.round(amplitudes, 2).tolist(),
                "phase": np.round(phases, 3).tolist(),
                "telemetry": {
                    "hz": round(1000.0 / mean_dt, 1) if mean_dt > 0 else 0.0,
                    "jitter_ms": round(jitter_ms, 3),
                    "dropped": self.dropped_frames,
                    "crc_errors": self.crc_errors,
                },
            }

            if self.clients and self.loop:
                asyncio.run_coroutine_threadsafe(self._broadcast(json.dumps(frame_msg)), self.loop)

    async def _broadcast(self, message: str):
        stale = []
        for ws in list(self.clients):
            try:
                await ws.send_text(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)


bridge = SerialCSIBridge()


@asynccontextmanager
async def lifespan(app: FastAPI):
    bridge.start(asyncio.get_running_loop())
    yield
    bridge.stop()


app = FastAPI(title="ESP32 CSI Ingestion Bridge", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "port": bridge.port,
        "baud": bridge.baud,
        "total_frames": bridge.total_frames,
        "dropped_frames": bridge.dropped_frames,
        "crc_errors": bridge.crc_errors,
        "mean_dt_ms": round(float(np.mean(bridge.dt_history_ms)), 3) if bridge.dt_history_ms else None,
        "jitter_ms": round(float(np.std(bridge.dt_history_ms)), 3) if bridge.dt_history_ms else None,
    }


@app.websocket("/ws/csi")
async def csi_websocket(ws: WebSocket):
    await ws.accept()
    bridge.clients.add(ws)
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            cmd = msg.get("cmd")
            if cmd == "set_rate" and "hz" in msg:
                bridge.send_command(f"RATE {int(msg['hz'])}")
            elif cmd == "set_channel" and "channel" in msg:
                bridge.send_command(f"CHAN {int(msg['channel'])}")
    except WebSocketDisconnect:
        bridge.clients.discard(ws)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
