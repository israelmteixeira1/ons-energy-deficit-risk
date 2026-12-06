import numpy as np
import pandas as pd
import pytest

from notebook.temporal_labels import label_temporal_fold


def test_fold_thresholds_depend_only_on_training_and_apply_to_validation():
    dates = pd.date_range('2024-01-01', periods=6)
    df = pd.DataFrame({'DATA_REFERENCIA': dates, 'INTERCAMBIO_MW_MEDIO_DIA': [0, 10, 20, 30, -1000, 1000]})
    thresholds, train, validation = label_temporal_fold(df, [0, 1, 2, 3], [4, 5])
    assert thresholds == pytest.approx((6, 15))
    assert train.tolist() == ['Alto', 'Medio', 'Baixo', 'Baixo']
    assert validation.tolist() == ['Alto', 'Baixo']
    df.loc[4:, 'INTERCAMBIO_MW_MEDIO_DIA'] = [10000, 20000]
    assert label_temporal_fold(df, [0, 1, 2, 3], [4, 5])[0] == pytest.approx(thresholds)


@pytest.mark.parametrize(('train_positions', 'validation_positions'), [
    ([0, 0, 1], [4, 5]),
    ([1, 0, 2], [4, 5]),
    ([0, 1], [4, 4, 5]),
    ([0, 1], [5, 4]),
    ([-1, 0], [1, 2]),
    ([-6, 0], [4, 5]),
    (slice(2, None, -1), [4, 5]),
])
def test_fold_rejects_duplicate_or_out_of_order_positions(train_positions, validation_positions):
    df = pd.DataFrame({'DATA_REFERENCIA': pd.date_range('2024-01-01', periods=6),
                       'INTERCAMBIO_MW_MEDIO_DIA': range(6)})
    with pytest.raises(ValueError, match='positions'):
        label_temporal_fold(df, train_positions, validation_positions)


def test_fold_accepts_ordered_noncontiguous_positions_and_preserves_indices():
    df = pd.DataFrame({'DATA_REFERENCIA': pd.date_range('2024-01-01', periods=6),
                       'INTERCAMBIO_MW_MEDIO_DIA': [0, 10, 20, 30, -1000, 1000]},
                      index=['a', 'b', 'c', 'd', 'e', 'f'])
    thresholds, train, validation = label_temporal_fold(df, [0, 2, 3], [-2, -1])
    assert thresholds == pytest.approx((8, 20))
    assert train.index.tolist() == ['a', 'c', 'd']
    assert validation.index.tolist() == ['e', 'f']
    assert validation.tolist() == ['Alto', 'Baixo']


def test_fold_rejects_non_strict_temporal_separation():
    df = pd.DataFrame({'DATA_REFERENCIA': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-02']), 'INTERCAMBIO_MW_MEDIO_DIA': [1, 2, 3]})
    with pytest.raises(ValueError, match='temporal'):
        label_temporal_fold(df, [0, 1], [2])


def test_fold_rejects_missing_or_infinite_values():
    df = pd.DataFrame({'DATA_REFERENCIA': pd.date_range('2024-01-01', periods=3), 'INTERCAMBIO_MW_MEDIO_DIA': [1, np.nan, 3]})
    with pytest.raises(ValueError, match='finit'):
        label_temporal_fold(df, [0, 1], [2])
