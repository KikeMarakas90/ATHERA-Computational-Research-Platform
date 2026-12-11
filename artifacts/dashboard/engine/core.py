import numpy as np
from collections import deque


class AtheraEngine:
    """
    AEDRON–ATHERA v0.6 Scientific Foundation Engine

    Changes from v0.5:
    - H_min floor applied in compute_step clip (was using 0.0 hardcoded)
    - hysteresis_sensitivity raised 0.08 → 0.25: shallow pre-collapse
      margin dips now produce a visible accumulator signal
    - Docstring and version corrected to v0.6
    """

    def __init__(
        self,
        alpha_base: float,
        gamma: float,
        k: float,
        H_init: float = 0.30,
        Phi_init: float = 0.60,
        fatigue_init: float = 0.00,
        H_min: float = 0.01,
        H_max: float = 1.50,
        min_adaptive: float = 0.005,
        seed: int | None = None,
        delay_window: int = 5,
    ):
        self.alpha_base = alpha_base
        self.gamma = gamma
        self.k = k
        self.H_min = H_min
        self.H_max = H_max
        self.min_adaptive = min_adaptive

        self.H = H_init
        self.Phi_s = Phi_init
        self.F = fatigue_init

        self.rng = np.random.default_rng(seed)
        self.pressure_memory = deque(maxlen=delay_window)
        self.entropy_memory = deque(maxlen=delay_window)

        # Hysteresis accumulator: depth × duration of negative margin
        self.hysteresis_accumulator = 0.0
        self.hysteresis_decay = 0.05        # drag dissipation rate
        self.hysteresis_sensitivity = 0.25  # raised from 0.08 so shallow dips are visible

        # Collapse tracking: sticky state, rupture suppressed post-collapse
        self.collapsed = False

        self.previous_H = H_init
        self.previous_margin = 0.0

        self._validate_parameters()

    def _validate_parameters(self):
        if not 0 < self.alpha_base <= 1:
            raise ValueError("alpha_base must be within (0, 1].")
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must be within (0, 1].")
        if not 0 < self.k <= 2:
            raise ValueError("k must be within (0, 2].")
        if not 0 <= self.H_min < self.H_max:
            raise ValueError("H_min must be within [0, H_max).")
        if not self.H_min <= self.H <= self.H_max:
            raise ValueError(f"H_init must be within [{self.H_min}, {self.H_max}].")
        if not 0.1 <= self.Phi_s <= 1.0:
            raise ValueError("Phi_init must be within [0.1, 1.0].")
        if not 0 <= self.F <= 1.0:
            raise ValueError("fatigue_init must be within [0, 1].")

    def generate_pressure(
        self,
        t: int,
        mode: str = "Volatile (Sine + Noise)",
        P_base: float = 0.40,
        amplitude: float = 0.30,
        noise_level: float = 0.10,
    ) -> float:

        if mode == "Pure Noise (Titanic)":
            P = self.rng.uniform(0.20, 1.00)
        elif mode == "Volatile (Sine + Noise)":
            P = P_base + amplitude * np.sin(0.20 * t) + self.rng.normal(0, noise_level)
        elif mode == "Stable Pressure":
            P = P_base
        elif mode == "Shock Event":
            shock = 0.55 if 50 <= t <= 80 else 0.0
            P = P_base + shock + self.rng.normal(0, noise_level)
        elif mode == "Crisis Wave":
            crisis = 0.35 * np.exp(-((t - 90) ** 2) / 900)
            P = P_base + crisis + self.rng.normal(0, noise_level)
        elif mode == "Regulatory Disruption":
            step = 0.35 if t >= 80 else 0.0
            P = P_base + step + self.rng.normal(0, noise_level)
        elif mode == "Recovery Cycle":
            P = P_base + 0.25 * np.sin(0.08 * t) + self.rng.normal(0, noise_level)
        else:
            P = P_base

        return float(np.clip(P, 0.05, 1.00))

    def classify_regime(
        self,
        rupture: bool,
        margin: float,
        recovery_velocity: float,
    ) -> str:
        # Collapse is sticky: once entered it persists
        if self.collapsed:
            return "COLLAPSED"

        if rupture and margin < -0.20:
            self.collapsed = True
            return "COLLAPSED"

        if rupture:
            return "FRACTURING"

        # Rising entropy with thin margin → CRITICAL, not ADAPTIVE
        if margin < 0.05:
            return "CRITICAL"

        if recovery_velocity < -0.01 and margin < 0.15:
            return "CRITICAL"

        if recovery_velocity > 0.005 and margin > 0.05:
            return "RECOVERY"

        if margin > 0.25:
            return "STABLE"

        return "ADAPTIVE"

    def compute_step(
        self,
        P: float,
        dt: float = 1.0,
        enable_fatigue: bool = True,
        enable_memory: bool = True,
        enable_hysteresis: bool = True,
    ) -> dict:

        self.pressure_memory.append(P)
        self.entropy_memory.append(self.H)

        delayed_pressure = (
            float(np.mean(self.pressure_memory))
            if enable_memory and len(self.pressure_memory) > 0
            else P
        )

        delayed_entropy = (
            float(np.mean(self.entropy_memory))
            if enable_memory and len(self.entropy_memory) > 0
            else self.H
        )

        # 1. Basal entropy: organisations never reach perfect zero-entropy state
        basal_entropy = 0.0025

        # 2. Fatigue accumulation and recovery
        fatigue_accumulation = 0.018 * max(P - 0.45, 0) + 0.012 * max(self.H - 0.50, 0)
        fatigue_recovery = 0.010 * self.Phi_s * max(1 - P, 0)

        if enable_fatigue:
            self.F = float(np.clip(
                self.F + (fatigue_accumulation - fatigue_recovery) * dt, 0.0, 1.0
            ))
        else:
            self.F = 0.0

        # 3. Adaptive damping
        fatigue_penalty = 1 - 0.55 * self.F
        entropy_penalty = 1 - 0.35 * min(self.H, 1.0)

        alpha_eff = self.alpha_base * fatigue_penalty * entropy_penalty
        alpha_eff = float(np.clip(alpha_eff, 0.005, self.alpha_base))

        # 4. Hysteresis accumulator: depth × duration
        if enable_hysteresis:
            if self.previous_margin < 0:
                self.hysteresis_accumulator += (
                    self.hysteresis_sensitivity * abs(self.previous_margin) * (1 + self.F)
                )
            else:
                self.hysteresis_accumulator = max(
                    0.0,
                    self.hysteresis_accumulator - self.hysteresis_decay
                )
            hysteresis_drag = float(np.clip(self.hysteresis_accumulator, 0.0, 0.30))
        else:
            self.hysteresis_accumulator = 0.0
            hysteresis_drag = 0.0

        # 5. Entropy generation and coherence recovery
        entropy_generation = (
            basal_entropy
            + self.gamma * delayed_pressure * (1 - self.Phi_s)
            + 0.020 * self.F
        )

        coherence_recovery = alpha_eff * self.Phi_s * (1 - min(delayed_entropy, 1.0))
        coherence_recovery = max(coherence_recovery - hysteresis_drag, 0)

        # 6. Entropy update — clipped between H_min and H_max
        dH = entropy_generation - coherence_recovery
        prev_H = self.H
        self.H = float(np.clip(self.H + dH * dt, self.H_min, self.H_max))

        # Saturation event detection
        saturation_reached = (prev_H < self.H_max) and (self.H >= self.H_max)

        # 7. Adaptive capacity with floor; Phi update with conditional recovery_boost
        raw_adaptive = self.gamma * (1 - self.F) * (1 - abs(self.H - 0.45))
        adaptive_capacity = float(np.clip(raw_adaptive, self.min_adaptive, 1.0))

        recovery_velocity_pre = self.previous_H - self.H
        in_recovery = (recovery_velocity_pre > 0.005) and (self.previous_margin > 0.05)
        recovery_boost = 0.015 * adaptive_capacity if in_recovery else 0.0

        dPhi = (
            -0.012 * self.H
            - 0.020 * self.F
            + 0.006 * adaptive_capacity
            + recovery_boost
        )

        self.Phi_s = float(np.clip(self.Phi_s + dPhi * dt, 0.1, 1.0))

        # 8. Rupture condition
        stress_load = self.H * P * (1 + 0.35 * self.F)
        resilience_threshold = self.k * self.Phi_s * (1 - 0.25 * self.F)

        resilience_margin = resilience_threshold - stress_load
        rupture_raw = stress_load > resilience_threshold

        # Rupture suppressed post-collapse
        rupture = rupture_raw and not self.collapsed

        recovery_velocity = self.previous_H - self.H
        regime = self.classify_regime(rupture_raw, resilience_margin, recovery_velocity)

        self.previous_margin = resilience_margin
        self.previous_H = self.H

        return {
            "H": self.H,
            "Phi_s": self.Phi_s,
            "P": float(P),
            "delayed_pressure": delayed_pressure,
            "delayed_entropy": delayed_entropy,
            "fatigue": self.F,
            "alpha_eff": alpha_eff,
            "entropy_generation": float(entropy_generation),
            "coherence_recovery": float(coherence_recovery),
            "dH": float(dH),
            "dPhi": float(dPhi),
            "adaptive_capacity": adaptive_capacity,
            "stress_load": float(stress_load),
            "resilience_threshold": float(resilience_threshold),
            "resilience_margin": float(resilience_margin),
            "recovery_velocity": float(recovery_velocity),
            "rupture": bool(rupture),
            "saturation_reached": bool(saturation_reached),
            "hysteresis_accumulator": float(self.hysteresis_accumulator),
            "regime": regime,
        }

    def reset(
        self,
        H_init: float = 0.30,
        Phi_init: float = 0.60,
        fatigue_init: float = 0.00,
    ):
        self.H = max(H_init, self.H_min)
        self.Phi_s = Phi_init
        self.F = fatigue_init
        self.pressure_memory.clear()
        self.entropy_memory.clear()
        self.hysteresis_accumulator = 0.0
        self.collapsed = False
        self.previous_margin = 0.0
        self.previous_H = max(H_init, self.H_min)
        self._validate_parameters()
