"""Experimental fold-local label construction; does not train or publish a model."""

import numpy as np
import pandas as pd


def label_temporal_fold(frame, train_positions, validation_positions):
    """Fit q20/q50 on training rows only; apply the frozen cuts to both sets.

    Positions are iloc positions in a single chronologically ordered daily frame.
    Each partition's positions must be unique and strictly increasing after iloc
    resolves negative positions. Returns ((q20, q50), train labels, validation
    labels), retaining original indices.
    """
    train = frame.iloc[train_positions]
    validation = frame.iloc[validation_positions]
    if train.empty or validation.empty:
        raise ValueError('Both temporal partitions must be nonempty')
    row_positions = pd.Series(np.arange(len(frame)))
    for positions in (train_positions, validation_positions):
        selected = row_positions.iloc[positions].to_numpy()
        if np.any(np.diff(selected) <= 0):
            raise ValueError('Partition positions must be unique and strictly increasing')
    dates = pd.to_datetime(frame['DATA_REFERENCIA'], errors='coerce')
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError('Invalid temporal ordering')
    if dates.iloc[train_positions].max() >= dates.iloc[validation_positions].min():
        raise ValueError('Partitions must have strict temporal separation')
    values = pd.to_numeric(frame['INTERCAMBIO_MW_MEDIO_DIA'], errors='coerce')
    train_values = values.iloc[train_positions]
    val_values = values.iloc[validation_positions]
    if not np.isfinite(train_values).all() or not np.isfinite(val_values).all():
        raise ValueError('Exchange values must be finite')
    q20, q50 = train_values.quantile([0.2, 0.5]).tolist()

    def label(series):
        return pd.Series(np.select([series <= q20, series <= q50], ['Alto', 'Medio'], default='Baixo'), index=series.index)

    return (q20, q50), label(train_values), label(val_values)
