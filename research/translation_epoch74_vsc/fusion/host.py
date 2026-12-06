"""Connect the causal depth runtime to the opt-in r2 WASM consumer."""
from math import isfinite


class DepthFactorHost:
    def __init__(self, queue, *, sigma_m, gate=11.345, history=128):
        if not isfinite(sigma_m) or sigma_m <= 0:
            raise ValueError("sigma_m must be finite and positive")
        if not isfinite(gate) or gate <= 0 or history < 2:
            raise ValueError("invalid innovation gate or history size")
        self.queue = queue
        self.variance = sigma_m**2
        self.gate = gate
        self.history = history
        self.reset()

    def reset(self):
        self.times = {}

    def before_sensor_step(self, runtime, timestamp_s, gray, intrinsics,
                           gyro_orientation, camera_to_body):
        """Run the producer and queue its result before calling WASM step."""
        measurement = runtime.push(round(timestamp_s * 1_000_000_000), gray,
                                   intrinsics, gyro_orientation, camera_to_body)
        return self.before_step(timestamp_s, measurement), measurement

    def before_step(self, timestamp_s, measurement=None):
        """Record the exact step time and queue a valid factor ending now."""
        ns = round(timestamp_s * 1_000_000_000)
        if self.times and ns <= next(reversed(self.times)):
            raise ValueError("timestamps must increase within each episode")
        self.times[ns] = timestamp_s
        while len(self.times) > self.history:
            del self.times[next(iter(self.times))]
        if measurement is None or not measurement["valid"]:
            return False
        if measurement["frame"] != "body_at_start":
            raise ValueError("expected displacement expressed in the older body frame")
        if measurement["end_timestamp_ns"] != ns:
            raise ValueError("factor must end at the current step")
        start = self.times.get(measurement["start_timestamp_ns"])
        if start is None:
            return False
        delta = tuple(float(value) for value in measurement["displacement_body_start_m"])
        if len(delta) != 3 or not all(map(isfinite, delta)):
            raise ValueError("expected a finite three-component displacement")
        return bool(self.queue(float(start), float(timestamp_s), *delta,
                               self.variance, self.gate))
