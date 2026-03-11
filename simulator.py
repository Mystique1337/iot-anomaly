"""
simulator.py
IoT-ML-Cloud Framework — Real-Time Sensor Stream Simulator
Generates production data based on learned distributions from the NNPCL field data.
Supports fault injection for Test Cases (§3.9).
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class WellProfile:
    """Statistical profile learned from historical data."""
    gross_mu: float = 5000
    gross_sig: float = 1500
    net_ratio: float = 0.6
    bsw_mu: float = 40.0
    bsw_sig: float = 8.0
    pressure_mu: float = 300.0
    pressure_sig: float = 50.0
    temp_mu: float = 50.0
    temp_sig: float = 3.0
    water_mu: float = 2000.0


def learn_profile(df: pd.DataFrame) -> WellProfile:
    """Learn a WellProfile from historical data."""
    active = df[df.get("ACTIVE", True) == True] if "ACTIVE" in df.columns else df
    active = active[active.get("GROSS", 0) > 0] if "GROSS" in active.columns else active

    if len(active) < 10:
        return WellProfile()

    gross = active["GROSS"].values if "GROSS" in active.columns else np.array([5000])
    net = active["NET"].values if "NET" in active.columns else gross * 0.6
    bsw = active["BSW_PCT"].values if "BSW_PCT" in active.columns else np.array([40])
    pressure = active["PRESSURE"].values if "PRESSURE" in active.columns else np.array([300])
    temp = active["TEMP"].values if "TEMP" in active.columns else np.array([50])
    water = active["WATER"].values if "WATER" in active.columns else gross * 0.4

    return WellProfile(
        gross_mu=float(np.nanmean(gross)),
        gross_sig=float(np.nanstd(gross)) or 1000,
        net_ratio=float(np.nanmean(net) / max(np.nanmean(gross), 1)),
        bsw_mu=float(np.nanmean(bsw)),
        bsw_sig=float(np.nanstd(bsw)) or 5,
        pressure_mu=float(np.nanmean(pressure)),
        pressure_sig=float(np.nanstd(pressure)) or 30,
        temp_mu=float(np.nanmean(temp)),
        temp_sig=float(np.nanstd(temp)) or 3,
        water_mu=float(np.nanmean(water)),
    )


FAULT_TYPES = [
    "equipment_failure",
    "water_breakthrough",
    "gas_slugging",
    "pressure_decline",
    "sensor_drift",
    "oil_theft",
]

FAULT_INFO = {
    "equipment_failure": {
        "label": "Equipment Failure",
        "icon": "🔧",
        "severity": "CRITICAL",
        "desc": "Pump/valve failure — progressive production collapse (Test Case 2 pattern)",
        "duration": 8,
    },
    "water_breakthrough": {
        "label": "Water Breakthrough",
        "icon": "💧",
        "severity": "CRITICAL",
        "desc": "Water coning — BSW climbs ~3%/tick for 12 ticks (§3.4.2 BSW analysis)",
        "duration": 12,
    },
    "gas_slugging": {
        "label": "Gas Slugging",
        "icon": "🌊",
        "severity": "WARNING",
        "desc": "Transient multiphase — flow spikes & pressure oscillation (Test Case 2, §3.9.2)",
        "duration": 10,
    },
    "pressure_decline": {
        "label": "Pressure Decline",
        "icon": "📉",
        "severity": "WARNING",
        "desc": "Reservoir depletion or tubing leak — ~20 psig/tick drop",
        "duration": 10,
    },
    "sensor_drift": {
        "label": "Sensor Drift",
        "icon": "📡",
        "severity": "WARNING",
        "desc": "IoT sensor malfunction — temperature drifts, noisy readings",
        "duration": 14,
    },
    "oil_theft": {
        "label": "Oil Theft / Bunkering",
        "icon": "🚨",
        "severity": "CRITICAL",
        "desc": "Illegal siphoning — 8%/tick production loss without pressure change (Nigerian context §1.2)",
        "duration": 8,
    },
}


class SensorSimulator:
    """
    Generates synthetic IoT sensor data based on a learned well profile.
    Supports fault injection for demo and testing.
    """

    def __init__(self, profile: WellProfile, channel_name: str = "Well"):
        self.profile = profile
        self.channel = channel_name
        self.tick = 0
        self.state = {
            "gross": profile.gross_mu,
            "bsw": profile.bsw_mu,
            "pressure": profile.pressure_mu,
            "temp": profile.temp_mu,
        }
        self.active_fault: Optional[str] = None
        self.fault_tick = 0
        self.fault_duration = 0

    def inject_fault(self, fault_type: str):
        if fault_type in FAULT_INFO:
            self.active_fault = fault_type
            self.fault_tick = 0
            self.fault_duration = FAULT_INFO[fault_type]["duration"]

    def clear_fault(self):
        self.active_fault = None
        self.fault_tick = 0

    def generate(self) -> dict:
        """Generate one data point simulating IoT sensor reading."""
        self.tick += 1
        self.fault_tick += 1
        p = self.profile
        s = self.state

        # ── Natural dynamics with noise + mean reversion ──
        gross = s["gross"] + np.random.randn() * p.gross_sig * 0.08
        gross += (p.gross_mu - gross) * 0.05
        gross = np.clip(gross, p.gross_mu * 0.1, p.gross_mu * 2.0)

        bsw = s["bsw"] + np.random.randn() * 1.2
        bsw += (p.bsw_mu - bsw) * 0.03
        bsw = np.clip(bsw, 1, 85)

        pressure = s["pressure"] + np.random.randn() * 14
        pressure += (p.pressure_mu - pressure) * 0.04
        pressure = np.clip(pressure, 80, 650)

        temp = s["temp"] + np.random.randn() * 0.7
        temp += (p.temp_mu - temp) * 0.04
        temp = np.clip(temp, 35, 72)

        is_anomaly = False
        fault_label = None

        # ── Apply fault ──
        if self.active_fault and self.fault_tick <= self.fault_duration:
            is_anomaly = True
            fault_label = self.active_fault
            ft = self.fault_tick

            if self.active_fault == "equipment_failure":
                gross *= max(0.02, 1 - ft * 0.2)
                pressure *= max(0.3, 1 - ft * 0.12)
            elif self.active_fault == "water_breakthrough":
                bsw += ft * 3.0
                gross *= 1.04
            elif self.active_fault == "gas_slugging":
                gross += (1 if np.random.rand() > 0.5 else -1) * p.gross_sig * (0.5 + ft * 0.12)
                pressure += np.random.randn() * 45
            elif self.active_fault == "pressure_decline":
                pressure -= ft * 20
                gross *= max(0.35, 1 - ft * 0.07)
            elif self.active_fault == "sensor_drift":
                temp += ft * 2.0
                gross += np.random.randn() * p.gross_sig * 0.5
            elif self.active_fault == "oil_theft":
                gross *= max(0.1, 1 - 0.08 * ft)

            if self.fault_tick >= self.fault_duration:
                self.active_fault = None
        else:
            self.active_fault = None

        # ── Random anomaly ~4% ──
        if not is_anomaly and np.random.rand() < 0.04:
            is_anomaly = True
            r = np.random.rand()
            if r < 0.3:
                gross *= 0.25 + np.random.rand() * 0.3
                fault_label = "random_dip"
            elif r < 0.55:
                bsw += 15 + np.random.randn() * 5
                fault_label = "bsw_spike"
            elif r < 0.75:
                pressure -= 100 + np.random.randn() * 30
                fault_label = "pressure_anomaly"
            else:
                gross *= 1.5 + np.random.rand() * 0.5
                fault_label = "production_surge"

        # ── Finalize values ──
        gross = max(0, round(gross))
        bsw = np.clip(round(bsw, 1), 0, 100)
        net = max(0, round(gross * (1 - bsw / 100)))
        water = gross - net
        pressure = int(np.clip(round(pressure), 50, 700))
        temp = round(np.clip(temp, 30, 75), 1)
        flow_rate = max(0, gross + round(np.random.randn() * gross * 0.02))

        # Discrepancy Rate (Eq. 53)
        dr = abs(gross - flow_rate) / gross * 100 if gross > 0 else 0

        # Mass Balance Deviation (Eq. 55)
        mb_dev = abs(gross - (net + water)) / gross * 100 if gross > 0 else 0

        self.state = {"gross": gross, "bsw": bsw, "pressure": pressure, "temp": temp}

        return {
            "tick": self.tick,
            "GROSS": gross,
            "NET": net,
            "WATER": water,
            "BSW_PCT": bsw,
            "PRESSURE": pressure,
            "TEMP": temp,
            "FLOW_RATE": flow_rate,
            "DR": round(dr, 2),
            "MB_DEV": round(mb_dev, 2),
            "is_anomaly_injected": is_anomaly,
            "fault_label": fault_label,
        }

    def generate_feature_vector(self, point: dict, history: list) -> np.ndarray:
        """
        Build the same feature vector used by the ML models from a simulated point + history.
        Must match the order from data_processor.get_feature_matrix.
        """
        gross_hist = [h["GROSS"] for h in history]
        net_hist = [h["NET"] for h in history]
        water_hist = [h["WATER"] for h in history]
        pressure_hist = [h["PRESSURE"] for h in history]
        bsw_hist = [h["BSW_PCT"] for h in history]

        def ma(arr, n):
            if not arr:
                return 0.0
            s = arr[-n:]
            return sum(s) / len(s)

        def std(arr, n):
            s = arr[-n:]
            if len(s) < 2:
                return 0.0
            m = sum(s) / len(s)
            return (sum((x - m) ** 2 for x in s) / len(s)) ** 0.5

        def lag(arr, n):
            return arr[-n] if len(arr) >= n else (arr[0] if arr else 0)

        bsw_trend = 0
        if len(bsw_hist) >= 2:
            bsw_trend = (bsw_hist[-1] - bsw_hist[-2]) if len(bsw_hist) >= 2 else 0

        features = [
            point["GROSS"],
            point["WATER"],
            point["BSW_PCT"],
            point["PRESSURE"],
            point["TEMP"],
            ma(gross_hist, 7),     # GROSS_MA7
            ma(gross_hist, 30),    # GROSS_MA30
            std(gross_hist, 7),    # GROSS_STD7
            ma(net_hist, 7),       # NET_MA7
            ma(net_hist, 30),      # NET_MA30
            ma(water_hist, 7),     # WATER_MA7
            ma(pressure_hist, 7),  # PRESSURE_MA7
            lag(gross_hist, 1),    # GROSS_LAG1
            lag(gross_hist, 7),    # GROSS_LAG7
            lag(net_hist, 1),      # NET_LAG1
            lag(net_hist, 7),      # NET_LAG7
            bsw_trend,             # BSW_TREND
        ]

        return np.array(features, dtype=np.float64)
