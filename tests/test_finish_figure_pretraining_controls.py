"""Control collection uses existing declared predictions without fitting substitutes."""
import pytest
import yaml

from opera.run.finish_figure_comparisons import prepare
from opera.run.finish_figure_inputs import projects


def inventory(repo, models):
    directory = repo / 'data/paper_256_v3/analysis/local_test_20261109_four_allocations/analysis_inventory'
    directory.mkdir(parents=True)
    manifest = repo / 'registered_contrasts.yaml'
    manifest.write_text(yaml.safe_dump({'essential_contrasts': {}}))
    artifacts = []
    for model in models:
        prediction = repo / f'{model}.parquet'
        prediction.touch()
        artifacts.append(dict(model=model, seed=42, split='held_out', path=str(prediction),
                              data_contract='same-frozen-contract'))
    (directory / 'analysis.yaml').write_text(yaml.safe_dump(dict(
        artifacts=artifacts, contrast_manifest=str(manifest), bootstrap_replicates=1000)))


def test_collects_both_existing_controls_without_requiring_opera(tmp_path):
    inventory(tmp_path, ['J_L', 'J_RI', 'J_FZ'])
    output = tmp_path / 'controls'
    report = prepare(tmp_path, output, 'pretraining_controls')
    assert report['contrasts'] == {'P0': 'gain(J_L,J_RI)', 'P7': 'gain(J_L,J_FZ)'}
    assert report['missing_contrasts'] == {}
    config = yaml.safe_load((output / 'analysis.yaml').read_text())
    assert config['operating_points']['rules'] == []
    assert config['stratified_reanalysis'] == {}
    assert config['bootstrap_replicates'] == 1000


def test_missing_frozen_control_is_reported_without_substitution(tmp_path):
    inventory(tmp_path, ['J_L', 'J_RI'])
    report = prepare(tmp_path, tmp_path / 'controls', 'pretraining_controls')
    assert report['contrasts'] == {'P0': 'gain(J_L,J_RI)'}
    assert report['missing_contrasts'] == {'P7': ['J_FZ']}


def test_no_controls_blocks_without_writing_an_analysis(tmp_path):
    inventory(tmp_path, ['J_L'])
    output = tmp_path / 'controls'
    with pytest.raises(ValueError, match='No existing held-out'):
        prepare(tmp_path, output, 'pretraining_controls')
    assert not (output / 'analysis.yaml').exists()


def test_pretraining_control_results_are_in_final_harvest(tmp_path):
    closure = tmp_path / 'closure'
    sources = projects(tmp_path, tmp_path / 'national', closure)
    assert sources['focused_pretraining_controls'] == closure / 'comparisons_pretraining_controls'


def test_core_subgroups_include_requested_adapted_and_tabular_models(tmp_path):
    inventory(tmp_path, ['J_L', 'S_L', 'X', 'J_OA_OWN_L', 'R_EA', 'J_EA', 'XP'])
    registered = tmp_path / 'opera/configs/locked_prediction_analysis.example.yaml'
    registered.parent.mkdir(parents=True)
    registered.write_text(yaml.safe_dump({'patient_groups': {'sex': {'provenance': 'pre_index'}}}))
    prepare(tmp_path, tmp_path / 'core', 'core')
    config = yaml.safe_load((tmp_path / 'core/analysis.yaml').read_text())
    sex = config['stratified_reanalysis']['sex']
    assert {'R_EA', 'J_EA', 'XP', 'X'} <= set(sex['models'])
    assert {'FINAL_R_EA_VS_XP', 'FINAL_J_EA_VS_XP', 'FINAL_R_EA_VS_X'} <= set(sex['contrasts'])


def test_design_search_reads_tuning_only_and_adds_required_reference_sets(tmp_path):
    inventory(tmp_path, ['J_L', 'J_OA_OWN_L', 'R_L', 'R_PH_GE_L', 'R_PH_GE_F10_L', 'R_PF_OFF_F10_L'])
    path = tmp_path / 'data/paper_256_v3/analysis/local_test_20261109_four_allocations/analysis_inventory/analysis.yaml'
    config = yaml.safe_load(path.read_text())
    extra = [dict(a, split='tuning') for a in config['artifacts']]
    config['artifacts'] += extra
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / 'designs'
    report = prepare(tmp_path, out, 'design_search')
    result = yaml.safe_load((out / 'analysis.yaml').read_text())
    assert {a['split'] for a in result['artifacts']} == {'tuning'}
    assert result['design_search'] is True
    assert report['contrasts']['DS_R_PH_GE_F10_L__OFF_F10'] == 'gain(R_PH_GE_F10_L,R_PF_OFF_F10_L)'
    assert 'DS_R_PH_GE_L__OFF_F10' not in report['contrasts']
    assert report['contrasts']['DS_J_OA_OWN_L__J'] == 'gain(J_OA_OWN_L,J_L)'


def test_vocabulary_analysis_uses_fresh_metadata_and_only_registered_group(tmp_path):
    import pandas as pd
    inventory(tmp_path, ['J_L', 'S_L', 'X', 'J_OA_OWN_L', 'R_EA'])
    registered = tmp_path / 'opera/configs/locked_prediction_analysis.example.yaml'
    registered.parent.mkdir(parents=True)
    definition = {'provenance': 'pre_index', 'bins': [0, .8, .95, 1.]}
    registered.write_text(yaml.safe_dump({'patient_groups': {'national_vocabulary_coverage': definition}}))
    metadata = tmp_path / 'coverage_INTERNAL.parquet'
    pd.DataFrame({'subject_id': [1], 'national_vocabulary_coverage': [.9]}).to_parquet(metadata)
    out = tmp_path / 'coverage_analysis'
    prepare(tmp_path, out, 'vocabulary', metadata)
    config = yaml.safe_load((out / 'analysis.yaml').read_text())
    assert config['patient_metadata'] == str(metadata.resolve())
    assert config['patient_groups'] == {'national_vocabulary_coverage': definition}
    assert set(config['stratified_reanalysis']) == {'national_vocabulary_coverage'}


def test_logistic_only_analysis_reports_missing_comparator_and_has_no_subgroups(tmp_path):
    inventory(tmp_path, ['R_EA', 'LR'])
    out = tmp_path / 'logistic'
    report = prepare(tmp_path, out, 'logistic')
    assert report['contrasts'] == {'FINAL_R_EA_VS_LR': 'gain(R_EA,LR)'}
    config = yaml.safe_load((out / 'analysis.yaml').read_text())
    assert config['stratified_reanalysis'] == {}


def test_logistic_only_requires_predictions_instead_of_dropping_contrast(tmp_path):
    inventory(tmp_path, ['R_EA'])
    with pytest.raises(ValueError, match='LR'):
        prepare(tmp_path, tmp_path / 'logistic', 'logistic')
