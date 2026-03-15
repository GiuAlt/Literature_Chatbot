"""
data_formatter.py — Converts your AFM / experimental data into a structured
text summary that can be injected into the LLM prompt alongside literature context.

Supported inputs:
  - pandas DataFrame (from your existing JPK pipeline)
  - CSV file path
  - dict of summary statistics

Extend the format_* functions to match your actual data structure.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── Main entry point ───────────────────────────────────────────────────────────

def format_experiment(data, experiment_type: str = "afm_compression", label: str = "") -> str:
    """
    Convert experimental data to a plain-text summary for the LLM.

    Args:
        data:            DataFrame, CSV path, or dict of stats
        experiment_type: "afm_compression" | "oscillatory_sweep" | "force_curve" | "custom"
        label:           Optional label, e.g. "CytD-treated vs control"

    Returns:
        A formatted string ready to be embedded in a prompt.
    """
    if isinstance(data, (str, Path)):
        data = pd.read_csv(data)

    if experiment_type == "afm_compression":
        return _format_afm_compression(data, label)
    elif experiment_type == "oscillatory_sweep":
        return _format_oscillatory_sweep(data, label)
    elif experiment_type == "force_curve":
        return _format_force_curves(data, label)
    elif isinstance(data, dict):
        return _format_dict(data, label)
    else:
        return _format_generic_df(data, label)


# ── Formatters per experiment type ─────────────────────────────────────────────

def _format_afm_compression(df: pd.DataFrame, label: str) -> str:
    """
    Expected columns (adjust to match yours):
        condition, E_modulus_Pa, contact_time_s, recovery_ratio, cell_id
    """
    lines = [f"## AFM Compression Data — {label}" if label else "## AFM Compression Data"]

    if "condition" in df.columns:
        for condition, group in df.groupby("condition"):
            lines.append(f"\n### Condition: {condition}  (n = {len(group)} cells)")
            for col in ["E_modulus_Pa", "contact_time_s", "recovery_ratio"]:
                if col in group.columns:
                    vals = group[col].dropna()
                    lines.append(
                        f"  {col}: mean={vals.mean():.3g}, "
                        f"median={vals.median():.3g}, "
                        f"SD={vals.std():.3g}, "
                        f"IQR=[{vals.quantile(0.25):.3g}, {vals.quantile(0.75):.3g}]"
                    )
    else:
        lines.append(_summarise_numeric_columns(df))

    return "\n".join(lines)


def _format_oscillatory_sweep(df: pd.DataFrame, label: str) -> str:
    """
    Expected columns: frequency_Hz, G_prime_Pa, G_double_prime_Pa, condition
    """
    lines = [f"## Oscillatory Sweep Data — {label}" if label else "## Oscillatory Sweep Data"]

    if "condition" in df.columns:
        for condition, group in df.groupby("condition"):
            lines.append(f"\n### Condition: {condition}")
            if "frequency_Hz" in group.columns:
                freq_range = f"{group['frequency_Hz'].min():.2g} – {group['frequency_Hz'].max():.2g} Hz"
                lines.append(f"  Frequency range: {freq_range}")
            for col in ["G_prime_Pa", "G_double_prime_Pa"]:
                if col in group.columns:
                    vals = group[col].dropna()
                    lines.append(f"  {col}: min={vals.min():.3g}, max={vals.max():.3g}, mean={vals.mean():.3g}")

            # Loss tangent if both moduli present
            if "G_prime_Pa" in group.columns and "G_double_prime_Pa" in group.columns:
                tan_delta = group["G_double_prime_Pa"] / group["G_prime_Pa"]
                lines.append(f"  tan(δ) = G''/G': mean={tan_delta.mean():.3f} (>1 = viscous-dominant)")
    else:
        lines.append(_summarise_numeric_columns(df))

    return "\n".join(lines)


def _format_force_curves(df: pd.DataFrame, label: str) -> str:
    """
    Expected columns: condition, indentation_nm, force_nN, E_hertz_Pa, fit_quality
    """
    lines = [f"## Force Curve Data — {label}" if label else "## Force Curve Data"]
    lines.append(_summarise_numeric_columns(df))
    return "\n".join(lines)


def _format_dict(d: dict, label: str) -> str:
    """For when you pass in a pre-computed stats dict."""
    lines = [f"## Experimental Summary — {label}" if label else "## Experimental Summary"]
    for k, v in d.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def _format_generic_df(df: pd.DataFrame, label: str) -> str:
    lines = [f"## Experimental Data — {label}" if label else "## Experimental Data"]
    lines.append(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    lines.append(_summarise_numeric_columns(df))
    return "\n".join(lines)


def _summarise_numeric_columns(df: pd.DataFrame) -> str:
    """Generic numeric summary for any DataFrame."""
    lines = []
    for col in df.select_dtypes(include=[np.number]).columns:
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        lines.append(
            f"  {col}: mean={vals.mean():.3g}, SD={vals.std():.3g}, "
            f"min={vals.min():.3g}, max={vals.max():.3g}, n={len(vals)}"
        )
    return "\n".join(lines)


# ── Quick test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulate what your JPK pipeline might output
    sample_df = pd.DataFrame({
        "condition":      ["control"] * 10 + ["CytD"] * 10,
        "E_modulus_Pa":   np.random.lognormal(mean=7.5, sigma=0.4, size=20),
        "contact_time_s": np.random.normal(loc=2.0, scale=0.3, size=20),
        "recovery_ratio": np.random.normal(loc=0.85, scale=0.1, size=20),
    })
    print(format_experiment(sample_df, experiment_type="afm_compression", label="CytD vs Control"))
