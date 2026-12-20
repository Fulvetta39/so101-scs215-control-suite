"""Read the supply voltage at all six servos. Run it only while the service is stopped.

Exit code 0: fine. 1: low. 2: the arm does not answer.
"""

import sys
import tomllib
from pathlib import Path

import scservo_sdk as scs

VOLTAGE = 62  # SCS215 register, tenths of a volt
LOW = 4.7
READINGS = 120


def main() -> int:
    config = Path(__file__).resolve().parents[1] / "config.robot.toml"
    name = tomllib.loads(config.read_text(encoding="utf-8"))["robot"]["port"]
    port = scs.PortHandler(name)
    try:
        opened = port.openPort() and port.setBaudRate(1_000_000)
    except Exception:
        opened = False
    if not opened:
        print(f"打不开 {name}。检查 USB 线，或者服务是不是已经在运行。")
        return 2
    packets = scs.PacketHandler(1)
    lowest: dict[int, float] = {}
    try:
        for _ in range(READINGS):
            for servo in range(1, 7):
                value, result, _ = packets.read1ByteTxRx(port, servo, VOLTAGE)
                if result == 0:
                    lowest[servo] = min(lowest.get(servo, 99.0), value / 10)
    finally:
        port.closePort()
    missing = [str(s) for s in range(1, 7) if s not in lowest]
    if missing:
        print(f"{'、'.join(missing)} 号舵机没有回应。检查电源和舵机线。")
        return 2
    print("最低电压：" + "  ".join(f"{s}号 {v:.1f}V" for s, v in sorted(lowest.items())))
    if min(lowest.values()) < LOW:
        print(f"电压偏低（正常 4.8～5.0V，低于 {LOW}V 画的时候容易停）。")
        return 1
    print("电压正常。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
