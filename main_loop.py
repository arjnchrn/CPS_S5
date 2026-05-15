import time
import httpx
from modbus_bridge import PLCBilink

# 1. Connect to the Real Plant
plc = PLCBilink()
if not plc.connect():
    exit("Cannot proceed without PLC connection.")

# 2. Configure the Attacker Proxy Routing
# Modern httpx uses the singular 'proxy' argument
print("Initializing network client with mitmproxy routing...")
client = httpx.Client(proxy="http://127.0.0.1:8081")

print("Starting networked control loop...")
try:
    while True:
        # Step A: Read live state from the 3D plant
        current_level = plc.read_tank_level()
        raw_level = plc.read_tank_level()

        # Step B: Normalize the level for the ML Server
        # If the PLC gives 28.8 but the model only knows 0-10,
        # we scale it down so the API doesn't throw a 422 error.
        normalized_level = min(raw_level / 3.0, 10.0)

        # Step B: Ask the ML model for a setpoint, routed THROUGH the proxy client
        try:
            response = client.post(
                "http://127.0.0.1:8000/inference",
                json={"level": normalized_level, "q_in": 0.5, "valve": 0.5},
                timeout=2.0,
            )
            response.raise_for_status()

            # Extract the tampered setpoint
            final_setpoint = response.json()["setpoint"]

            # Step C: Write the (potentially poisoned) setpoint back to the plant
            plc.write_setpoint(final_setpoint)

            print(
                f"Level: {current_level:.2f} | Setpoint written to PLC: {final_setpoint:.2f}"
            )

        except httpx.RequestError as e:
            print(f"Network error routing to ML server: {e}")

        except httpx.HTTPStatusError as e:
            # This will print the exact validation error from FastAPI
            print(f"API Error {e.response.status_code}: {e.response.text}")

        except httpx.RequestError as e:
            print(f"Network error routing to ML server: {e}")

        # Run at 1Hz
        time.sleep(1.0)

except KeyboardInterrupt:
    print("Shutting down loop...")
finally:
    plc.close()
    client.close()  # Safely close the proxy connection
