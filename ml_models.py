"""
ml_models.py
IoT-ML-Cloud Framework — Layer 2: ML Analytics
Implements §3.5: SARIMAX (§3.5.1), Isolation Forest (§3.5.3),
XGBoost supervised classifier (§3.5.4), and SHAP explainability (§3.8.2).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score,
)
import xgboost as xgb
import shap
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# Attempt statsmodels — optional for SARIMAX
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_SARIMAX = True
except ImportError:
    HAS_SARIMAX = False


class ProductionModels:
    """
    Container for all three ML model tiers, trained on a single channel's data.
    """

    def __init__(self, channel_name: str):
        self.channel = channel_name
        self.scaler = StandardScaler()
        self.iso_forest = None
        self.xgb_model = None
        self.sarimax_model = None
        self.sarimax_results = None
        self.shap_explainer = None
        self.feature_names = []
        self.metrics = {}
        self.shap_values_summary = None
        self.is_trained = False

    # ─────────────────────────────────────────────────
    #  TIER 1: SARIMAX Statistical Forecasting (§3.5.1)
    # ─────────────────────────────────────────────────
    def train_sarimax(self, series: pd.Series, exog: pd.DataFrame = None,
                      order=(1, 1, 1), seasonal_order=(1, 0, 1, 7)):
        """
        Train SARIMAX on NET production time series.
        order = (p, d, q), seasonal_order = (P, D, Q, s)
        """
        if not HAS_SARIMAX:
            print(f"[{self.channel}] statsmodels not available, skipping SARIMAX")
            return

        # Use only active (non-zero) production
        active = series[series > 0].copy()
        if len(active) < 60:
            print(f"[{self.channel}] Insufficient data for SARIMAX ({len(active)} points)")
            return

        train_size = int(len(active) * 0.8)
        train, test = active.iloc[:train_size], active.iloc[train_size:]

        try:
            model = SARIMAX(
                train,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            results = model.fit(disp=False, maxiter=200)
            self.sarimax_model = model
            self.sarimax_results = results

            # Forecast on test set
            forecast = results.forecast(steps=len(test))
            forecast = forecast.clip(lower=0)

            # Metrics (§3.10.1)
            mae = mean_absolute_error(test, forecast)
            rmse = np.sqrt(mean_squared_error(test, forecast))
            mape = mean_absolute_percentage_error(test, forecast) * 100
            r2 = r2_score(test, forecast)

            self.metrics["sarimax"] = {
                "MAE": round(mae, 1),
                "RMSE": round(rmse, 1),
                "MAPE": round(mape, 2),
                "R2": round(r2, 4),
                "train_size": train_size,
                "test_size": len(test),
            }

            print(f"[{self.channel}] SARIMAX trained — MAPE: {mape:.2f}%, RMSE: {rmse:.1f}, R²: {r2:.4f}")
        except Exception as e:
            print(f"[{self.channel}] SARIMAX training failed: {e}")

    def sarimax_predict(self, steps: int = 30) -> np.ndarray:
        """Generate forecast for next `steps` periods."""
        if self.sarimax_results is None:
            return np.array([])
        try:
            return self.sarimax_results.forecast(steps=steps).clip(lower=0).values
        except:
            return np.array([])

    def sarimax_predict_single(self, recent_values: np.ndarray) -> float:
        """Quick single-step forecast given recent history."""
        if self.sarimax_results is None:
            return float(np.mean(recent_values)) if len(recent_values) else 0.0
        try:
            return float(self.sarimax_results.forecast(steps=1).clip(lower=0).iloc[0])
        except:
            return float(np.mean(recent_values)) if len(recent_values) else 0.0

    # ─────────────────────────────────────────────────
    #  TIER 2: Isolation Forest (§3.5.3)
    # ─────────────────────────────────────────────────
    def train_isolation_forest(self, X: np.ndarray, feature_names: list,
                                contamination: float = 0.05, n_estimators: int = 200):
        """
        Train Isolation Forest for unsupervised anomaly detection.
        X should contain: GROSS, NET, WATER, BSW_PCT, PRESSURE, TEMP + engineered.
        """
        # Remove rows with NaN/inf
        mask = np.isfinite(X).all(axis=1)
        X_clean = X[mask]

        if len(X_clean) < 50:
            print(f"[{self.channel}] Insufficient data for Isolation Forest")
            return

        self.scaler.fit(X_clean)
        X_scaled = self.scaler.transform(X_clean)

        self.iso_forest = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        self.iso_forest.fit(X_scaled)

        # Get anomaly labels for training data
        preds = self.iso_forest.predict(X_scaled)
        n_anomalies = (preds == -1).sum()
        scores = self.iso_forest.decision_function(X_scaled)

        self.metrics["isolation_forest"] = {
            "n_samples": len(X_clean),
            "n_anomalies": int(n_anomalies),
            "anomaly_rate": round(n_anomalies / len(X_clean) * 100, 2),
            "score_mean": round(float(scores.mean()), 4),
            "score_std": round(float(scores.std()), 4),
        }

        print(f"[{self.channel}] Isolation Forest trained — {n_anomalies}/{len(X_clean)} anomalies ({n_anomalies/len(X_clean)*100:.1f}%)")
        return preds, scores

    def iso_forest_predict(self, X_single: np.ndarray) -> tuple:
        """Predict anomaly for a single observation. Returns (is_anomaly, score)."""
        if self.iso_forest is None:
            return False, 0.0
        try:
            X_s = self.scaler.transform(X_single.reshape(1, -1))
            pred = self.iso_forest.predict(X_s)[0]
            score = self.iso_forest.decision_function(X_s)[0]
            return pred == -1, float(score)
        except:
            return False, 0.0

    # ─────────────────────────────────────────────────
    #  TIER 3: XGBoost Supervised Classifier (§3.5.4)
    # ─────────────────────────────────────────────────
    def train_xgboost(self, X: np.ndarray, y_anomaly: np.ndarray, feature_names: list):
        """
        Train XGBoost binary classifier for anomaly detection.
        y_anomaly: composite anomaly labels (0/1) from §3.5.4.
        """
        self.feature_names = feature_names

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y_anomaly)
        X_clean, y_clean = X[mask], y_anomaly[mask]

        if len(X_clean) < 50 or y_clean.sum() < 5:
            print(f"[{self.channel}] Insufficient labelled data for XGBoost")
            return

        X_train, X_test, y_train, y_test = train_test_split(
            X_clean, y_clean, test_size=0.2, random_state=42, stratify=y_clean
        )

        # Handle class imbalance
        scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

        self.xgb_model = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos,
            reg_alpha=0.1,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        self.xgb_model.fit(X_train, y_train, verbose=False)

        # Evaluate
        y_pred = self.xgb_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        self.metrics["xgboost"] = {
            "accuracy": round(report.get("accuracy", 0), 4),
            "precision": round(report.get("1", {}).get("precision", 0), 4),
            "recall": round(report.get("1", {}).get("recall", 0), 4),
            "f1": round(report.get("1", {}).get("f1-score", 0), 4),
            "confusion_matrix": cm.tolist(),
            "train_size": len(X_train),
            "test_size": len(X_test),
        }

        # SHAP explainability (§3.8.2)
        try:
            self.shap_explainer = shap.TreeExplainer(self.xgb_model)
            shap_vals = self.shap_explainer.shap_values(X_test[:100])
            mean_abs_shap = np.abs(shap_vals).mean(axis=0)
            self.shap_values_summary = dict(zip(feature_names, mean_abs_shap.tolist()))
        except Exception as e:
            print(f"[{self.channel}] SHAP computation failed: {e}")
            # Fallback to feature importance
            imp = self.xgb_model.feature_importances_
            self.shap_values_summary = dict(zip(feature_names, imp.tolist()))

        print(f"[{self.channel}] XGBoost trained — Acc: {report['accuracy']:.3f}, F1: {report.get('1',{}).get('f1-score',0):.3f}")
        self.is_trained = True

    def xgb_predict(self, X_single: np.ndarray) -> tuple:
        """Predict anomaly probability for single observation."""
        if self.xgb_model is None:
            return False, 0.0
        try:
            prob = self.xgb_model.predict_proba(X_single.reshape(1, -1))[0, 1]
            return prob > 0.5, float(prob)
        except:
            return False, 0.0

    def xgb_explain(self, X_single: np.ndarray) -> dict:
        """Get SHAP explanation for a single prediction."""
        if self.shap_explainer is None or self.xgb_model is None:
            return {}
        try:
            sv = self.shap_explainer.shap_values(X_single.reshape(1, -1))[0]
            return dict(zip(self.feature_names, sv.tolist()))
        except:
            return {}

    # ─────────────────────────────────────────────────
    #  SAVE / LOAD
    # ─────────────────────────────────────────────────
    def save(self, directory: str = "models"):
        Path(directory).mkdir(exist_ok=True)
        joblib.dump(self, Path(directory) / f"{self.channel}_models.pkl")
        print(f"[{self.channel}] Models saved to {directory}/")

    @staticmethod
    def load(channel_name: str, directory: str = "models"):
        path = Path(directory) / f"{channel_name}_models.pkl"
        if path.exists():
            return joblib.load(path)
        return None


def train_all_models(channels: dict, save_dir: str = "models") -> dict:
    """
    Train all three tiers for every channel.
    Returns dict of channel_name -> ProductionModels.
    """
    from data_processor import get_active_data, get_feature_matrix

    all_models = {}

    for name, df in channels.items():
        print(f"\n{'='*60}")
        print(f"  Training models for: {name}")
        print(f"{'='*60}")

        pm = ProductionModels(name)
        active = get_active_data(df)

        if len(active) < 60:
            print(f"  Skipping {name} — insufficient active data ({len(active)} rows)")
            continue

        # ── SARIMAX on NET ──
        if "NET" in active.columns:
            net_series = active["NET"]
            pm.train_sarimax(net_series)

        # ── Feature matrix ──
        X, y_net, feat_names, idx = get_feature_matrix(df, target="NET")

        # ── Isolation Forest ──
        iso_preds, iso_scores = None, None
        if X is not None and len(X) > 50:
            result = pm.train_isolation_forest(X, feat_names)
            if result is not None:
                iso_preds, iso_scores = result

        # ── Build composite anomaly labels (§3.5.4) ──
        active_for_labels = get_active_data(df)
        label_cols = ["MASS_BALANCE_FLAG", "SUDDEN_BSW_JUMP", "FLOWRATE_FLAG"]
        available_flags = [c for c in label_cols if c in active_for_labels.columns]

        if available_flags:
            composite = active_for_labels[available_flags].max(axis=1).values
        else:
            composite = np.zeros(len(active_for_labels))

        # Add Isolation Forest flags
        if iso_preds is not None and len(iso_preds) == len(composite):
            iso_flags = (iso_preds == -1).astype(int)
            composite = np.maximum(composite, iso_flags)

        # ── XGBoost ──
        if X is not None and len(X) == len(composite):
            pm.train_xgboost(X, composite, feat_names)

        pm.save(save_dir)
        all_models[name] = pm

    return all_models
