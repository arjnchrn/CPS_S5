import time
from pymodbus.client import ModbusTcpClient
import logging

# Configure logging to catch network drops
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PLC_IP = "127.0.0.1"
PLC_PORT = 502

# You will likely need to adjust these scaling factors based on the OpenPLC logic
SCALE_FACTOR = 1000.0


class PLCBilink:
    def __init__(self):
        self.client = ModbusTcpClient(PLC_IP, port=PLC_PORT)

    def connect(self):
        if not self.client.connect():
            logger.error(f"Failed to connect to PLC at {PLC_IP}:{PLC_PORT}")
            return False
        return True

    def read_tank_level(self) -> float:
        """Reads the current tank level from the PLC (%IW109)."""
        # %IW109 maps to Input Register 109.
        # Note: We use read_input_registers here, NOT holding registers!
        result = self.client.read_input_registers(address=109, count=1)
        if result.isError():
            logger.error("Error reading tank level from %IW109")
            return 0.0

        raw_value = result.registers[0]
        return raw_value / SCALE_FACTOR

    def write_setpoint(self, setpoint: float) -> bool:
        """Writes the setpoint to the actual Tank Output (%QW104)."""
        raw_value = int(setpoint * SCALE_FACTOR)

        # Change address from 1028 to 104
        result = self.client.write_register(address=104, value=raw_value)

        if result.isError():
            logger.error("Error writing to %QW104")
            return False
        return True

    def close(self):
        self.client.close()


if __name__ == "__main__":
    print("--- Testing Modbus Bridge ---")
    plc = PLCBilink()

    if plc.connect():
        print("[SUCCESS] Connected to OpenPLC at 192.168.95.2:502")

        try:
            print("Reading live tank level... (Press Ctrl+C to stop)")
            while True:
                level = plc.read_tank_level()
                print(f"Current Tank Level: {level}")
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\nStopping test...")
        finally:
            plc.close()
            print("Connection closed.")
    else:
        print("[FAILED] Could not connect to the PLC.")
