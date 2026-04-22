"""
HTTP Inference Client — drop-in replacement for local SetpointAdvisor
when the inference server is running on a Raspberry Pi.

Usage in simulation.py:
    from inference.http_client import RemoteAdvisor
    self.advisor = RemoteAdvisor(host="192.168.1.42", port=8000)

The RemoteAdvisor exposes the same .predict() interface as SetpointAdvisor,
so the simulation engine requires no other changes.

This is also the component that, in the real attack scenario, has its
HTTP response intercepted by the mitmproxy addon.
"""

import time
import logging
import httpx
from inference.model import SetpointAdvisor  # fallback

log = logging.getLogger("inference.http_client")


class RemoteAdvisor:
    """
    Calls the FastAPI inference server on a remote host (e.g. Raspberry Pi).
    Falls back to local model if the remote is unreachable.

    Measures per-call latency — used for the paper's overhead evaluation.
    """

    def __init__(
        self,
        host:           str   = "localhost",
        port:           int   = 8000,
        timeout:        float = 0.5,    # seconds — tight for real-time control
        fallback_local: bool  = True,
    ):
        self.base_url       = f"http://{host}:{port}"
        self.timeout        = timeout
        self.fallback_local = fallback_local
        self._local         = SetpointAdvisor() if fallback_local else None
        self._client        = httpx.Client(timeout=timeout)

        # Latency tracking
        self.latencies:     list[float] = []
        self.error_count:   int         = 0
        self.call_count:    int         = 0
        self._remote_up:    bool        = True

        self._check_health()

    def _check_health(self):
        try:
            r = self._client.get(f"{self.base_url}/health", timeout=1.0)
            if r.status_code == 200:
                log.info(f"Remote inference server at {self.base_url} is UP")
                self._remote_up = True
            else:
                log.warning(f"Remote server returned {r.status_code}")
                self._remote_up = False
        except Exception as e:
            log.warning(f"Remote server unreachable: {e} — using local fallback")
            self._remote_up = False

    def predict(self, level: float, q_in: float, valve: float = 0.5) -> float:
        self.call_count += 1

        if not self._remote_up:
            return self._local_fallback(level, q_in, valve)

        t0 = time.perf_counter()
        try:
            response = self._client.post(
                f"{self.base_url}/inference",
                json={"level": level, "q_in": q_in, "valve": valve},
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            self.latencies.append(latency_ms)

            if response.status_code == 200:
                data = response.json()
                sp   = float(data["setpoint"])

                # Forensic check: was the response tampered by mitmproxy?
                if data.get("_tampered"):
                    log.warning(
                        f"TAMPERED response detected! "
                        f"original={data.get('_original_sp')}  "
                        f"tampered={sp}  mode={data.get('_attack_mode')}"
                    )
                return sp
            else:
                log.warning(f"Inference server error {response.status_code}")
                self.error_count += 1
                return self._local_fallback(level, q_in, valve)

        except (httpx.TimeoutException, httpx.ConnectError) as e:
            log.error(f"Remote inference failed: {e} — using fallback")
            self.error_count  += 1
            self._remote_up    = False
            return self._local_fallback(level, q_in, valve)

    def _local_fallback(self, level, q_in, valve):
        if self._local:
            return self._local.predict(level, q_in, valve)
        return 5.0  # nominal hardcoded if no fallback

    def get_latency_stats(self) -> dict:
        if not self.latencies:
            return {"n": 0}
        lats = self.latencies
        return {
            "n":        len(lats),
            "mean_ms":  round(sum(lats) / len(lats), 3),
            "min_ms":   round(min(lats), 3),
            "max_ms":   round(max(lats), 3),
            "p95_ms":   round(sorted(lats)[int(len(lats) * 0.95)], 3),
            "errors":   self.error_count,
        }

    def close(self):
        self._client.close()

    def __del__(self):
        try:
            self._client.close()
        except Exception:
            pass
