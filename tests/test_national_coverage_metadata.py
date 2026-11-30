import numpy as np
import pandas as pd
import pytest
from opera.run.prepare_national_coverage_metadata import merge_coverage


def test_coverage_merge_preserves_metadata_and_requires_complete_roster():
    metadata = pd.DataFrame({'subject_id': [1, 2], 'split': ['train', 'held_out'], 'age': [60, 70]})
    coverage = pd.DataFrame({'subject_id': ['1', '2'], 'national_vocabulary_coverage': [.9, np.nan]})
    result = merge_coverage(metadata, coverage)
    assert result.age.tolist() == [60, 70] and result.split.tolist() == ['train', 'held_out']
    assert result.national_vocabulary_coverage.iloc[0] == .9
    with pytest.raises(ValueError, match='every metadata patient'):
        merge_coverage(metadata, coverage.iloc[:1])
    with pytest.raises(ValueError, match='unique'):
        merge_coverage(metadata, pd.concat([coverage, coverage.iloc[:1]]))
