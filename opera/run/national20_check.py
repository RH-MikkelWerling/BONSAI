"""Exploratory national-20 pretraining check; never changes registered fits.

Pre-specified in docs/NATIONAL20_CHECK_20261130.md. A national encoder
pretrained for 20 epochs (instead of 10) arrives as an external BONSAI
checkpoint. This add-on

1. ``prepare``  checks it against the epoch-10 national encoder (architecture,
                source vocabulary, completed epochs), exports it into the cohort's
                national-format vocabulary exactly as the epoch-10 encoder was
                exported (``bonsai.run.export_external_encoder``, same target
                vocabulary and seed), and clones the registered seed-42 J_E and R_E
                recipes into J_E_epoch20 and R_E_epoch20 with ONLY ``dapt_ckpt``
                changed;
2. ``fit``      trains and evaluates both through the normal claim/receipt path
                (``cutoff_recovery_worker one-job``) in its own queue root;
3. ``dapt``     (optional) domain-adaptive pretraining of the national-20 encoder
                with the corrected adaptation recipe that produced the current
                adapted encoder (``<root>/adapted/config.yaml``: 20 planned epochs,
                epoch-10 milestone, 2022-01-01 cutoff) with only the initialization
                checkpoint/vocabulary changed; the epoch-10 milestone is the adapted
                encoder, as for J_EA/R_EA;
4. ``fit-adapted`` (optional) J_EA_epoch20N and R_EA_epoch20N from that milestone,
                cloned from the corrected J_EA/R_EA jobs with only the encoder
                checkpoint and its direct-export provenance changed;
5. ``results``  paired contrasts in the corrected results machinery with the
                registered recipe (paper_registered_01), and calibration summaries;
6. ``package``  aggregates only, audited.

The ``N`` suffix keeps the adapted aliases distinct from the existing
J_EA_epoch20/R_EA_epoch20, which are 20 epochs of ADAPTATION from the 10-epoch
national encoder (``opera/run/cutoff_recovery_epoch20.py``).
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

from opera.run.cutoff_recovery_worker import read, completed, encoder_ready
from opera.run.finish_figure_inputs import immutable, sha

DIRECTORY = 'national20_check'
SCOPE = ('Exploratory national pretraining-budget check (20 vs 10 national epochs); '
         'no primary alias changes; R_EA stays OPERA')
SPLITS = ('held_out', 'tuning')
CONTEXT = ('X', 'XP')
NATIONAL = {'J_E': 'J_E_epoch20', 'R_E': 'R_E_epoch20'}
ADAPTED = {'J_EA': 'J_EA_epoch20N', 'R_EA': 'R_EA_epoch20N'}
EXPECTED_EPOCHS = 20
REFERENCE_EPOCHS = 10
# Configuration keys each derivation may change (flattened paths). Anything else refuses.
NATIONAL_CHANGES = frozenset({('dapt_ckpt',)})
ADAPTED_CHANGES = frozenset({('dapt_ckpt',), ('paper_run', 'direct_external_checkpoint')})
DAPT_CHANGES = frozenset({('paths', 'initialization_ckpt'), ('paths', 'initialization_vocab')})
# Encoder architecture that must match the epoch-10 national encoder (pretrain_transfer._CORE_CONFIG).
ARCHITECTURE = ('max_seqlen', 'hidden_size', 'num_layers', 'num_attention_heads', 'bias', 'causal',
                'value_bin_vocab_size', 'value_embedding_mode', 'abspos_encoding', 'rope_interleaved')
DEFAULT_NATIONAL_ROOT = Path('data/paper_256_v3_national_20261111')
BASE_RECIPE = 'paper_registered_01'
REQUIRED_STRATA = ('support_bin', 'endpoint_group', 'subtype_size')
MILESTONE = f'epoch_{REFERENCE_EPOCHS:03d}.ckpt'
CALIBRATION_TABLE = 'national20_calibration_by_horizon.csv'
PATIENT_COLUMNS = {'patient_id', 'subject_id', 'person_id', 'pid', 'cpr', 'pnr'}
_MISSING = object()


def directory(root):
    return Path(root)/DIRECTORY


def export_directory(root):
    return directory(root)/'encoders/national20_direct'


def dapt_directory(root):
    return directory(root)/'encoders/adapted'


def milestone_path(root):
    return dapt_directory(root)/'pretraining/version_0'/MILESTONE


# ── Config derivation ─────────────────────────────────────────────────────

def flatten(value, prefix=()):
    if isinstance(value, dict) and value:
        result = {}
        for key, child in value.items():
            result.update(flatten(child, prefix + (key,)))
        return result
    return {prefix: value}


def changed_paths(source, candidate):
    """Every flattened key path whose value differs (added, removed or changed)."""
    a, b = flatten(source), flatten(candidate)
    return {key for key in set(a) | set(b) if a.get(key, _MISSING) != b.get(key, _MISSING)}


def require_only(source, candidate, allowed, label):
    differences = changed_paths(source, candidate)
    extra = differences - set(allowed)
    if extra:
        raise ValueError(f'{label} differs from its reference beyond {sorted(allowed)}: {sorted(extra)}')
    if not differences:
        raise ValueError(f'{label} is identical to its reference; nothing to test')
    return differences


def check_fine_tuning_recipe(source, label):
    if int(source.get('seed', -1)) != 42:
        raise ValueError(f'{label}: expected the registered seed-42 recipe')
    if source.get('model', {}).get('freeze_encoder', False) or source.get('encoder_initialization') == 'random':
        raise ValueError(f'{label}: expected a fine-tuned pretrained encoder')
    if source.get('training', {}).get('train_patient_fraction') not in (None, 1, 1.):
        raise ValueError(f'{label}: expected the full-training-data recipe')
    if source.get('paths', {}).get('resume_ckpt') or source.get('source_opera_ckpt'):
        raise ValueError(f'{label}: has a supervised resume/initialization dependency')
    if source.get('dapt_embedding_store'):
        raise ValueError(f'{label}: uses a precomputed encoder embedding store')


def national_recipe(source, checkpoint):
    """Registered J_E/R_E config with only the national encoder checkpoint changed."""
    check_fine_tuning_recipe(source, 'national reference')
    if source.get('paper_run', {}).get('origin', 'E') != 'E':
        raise ValueError('Expected a direct national (origin E) recipe')
    candidate = copy.deepcopy(source)
    candidate['dapt_ckpt'] = str(Path(checkpoint).resolve())
    require_only(source, candidate, NATIONAL_CHANGES, 'national20 fit')
    return candidate


def adapted_recipe(source, adapted_checkpoint, direct_checkpoint):
    """Corrected J_EA/R_EA config with only the adapted encoder and its direct-export provenance changed."""
    check_fine_tuning_recipe(source, 'adapted reference')
    if not source.get('paper_run', {}).get('direct_external_checkpoint'):
        raise ValueError('Adapted reference lacks paper_run.direct_external_checkpoint')
    if int(source.get('cutoff_recovery', {}).get('expected_epochs', -1)) != REFERENCE_EPOCHS:
        raise ValueError('Adapted reference is not the corrected epoch-10 adaptation recipe')
    if Path(source['dapt_ckpt']).name != MILESTONE:
        raise ValueError('Adapted reference does not use the epoch-10 adaptation milestone')
    candidate = copy.deepcopy(source)
    candidate['dapt_ckpt'] = str(Path(adapted_checkpoint).resolve())
    candidate['paper_run']['direct_external_checkpoint'] = str(Path(direct_checkpoint).resolve())
    require_only(source, candidate, ADAPTED_CHANGES, 'adapted national20 fit')
    return candidate


def dapt_recipe(source, checkpoint, vocabulary):
    """Corrected adaptation config with only the initialization encoder/vocabulary changed."""
    training = source.get('training', {})
    if REFERENCE_EPOCHS not in [int(e) for e in training.get('checkpoint_milestone_epochs', [])]:
        raise ValueError('Corrected adaptation recipe has no epoch-10 milestone')
    if training.get('cutoff_date') != dict(year=2022, month=1, day=1) or not training.get('recovery_cutoff_audit'):
        raise ValueError('Corrected adaptation recipe lacks the audited 2022-01-01 cutoff')
    if source.get('paths', {}).get('ckpt_path'):
        raise ValueError('Corrected adaptation recipe resumes another run')
    if not source.get('paths', {}).get('initialization_ckpt'):
        raise ValueError('Corrected adaptation recipe does not initialize from the national encoder')
    candidate = copy.deepcopy(source)
    candidate['paths'].update(initialization_ckpt=str(Path(checkpoint).resolve()),
                              initialization_vocab=str(Path(vocabulary).resolve()))
    require_only(source, candidate, DAPT_CHANGES, 'national20 adaptation')
    return candidate


# ── Checkpoint compatibility ──────────────────────────────────────────────

def load_vocabulary(path):
    import torch
    value = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(value, dict) or not value:
        raise ValueError(f'Vocabulary is not a token-to-ID mapping: {path}')
    return value


def code_rows(state_dict):
    rows = {tuple(v.shape)[0] for k, v in state_dict.items() if k.endswith('embeddings.code_embedding.weight')}
    if len(rows) != 1:
        raise ValueError('Cannot identify the code-embedding table in the checkpoint')
    return rows.pop()


def recorded_epochs(path, data):
    """Completed pretraining epochs as recorded with the checkpoint, and where the number came from.

    A Lightning trainer checkpoint stores ``epoch`` (zero-based). A weights-only export may not,
    in which case the BONSAI checkpoint metadata (in the hyper-parameters or the
    ``checkpoint_metadata.json`` sidecar next to the file) is used. ``(None, None)`` if neither
    records it.
    """
    if data.get('epoch') is not None:
        return int(data['epoch']) + 1, 'checkpoint_epoch'
    metadata = data.get('hyper_parameters', {}).get('checkpoint_metadata') or {}
    for source, value in (('hyper_parameters_metadata', metadata.get('completed_epochs')),
                          ('hyper_parameters_metadata', (metadata.get('extra') or {}).get('completed_epochs'))):
        if value is not None:
            return int(value), source
    sidecar = Path(path).parent / 'checkpoint_metadata.json'
    if sidecar.is_file():
        value = (json.loads(sidecar.read_text()).get('extra') or {}).get('completed_epochs')
        if value is not None:
            return int(value), 'sidecar_metadata'
    return None, None


def national_checkpoint_record(path, source_rope_layout=None):
    """Raw national BONSAI pretraining checkpoint: identity, epochs, architecture, vocabulary rows."""
    import torch
    from bonsai.functional.pretrain_transfer import resolve_source_encoder_config
    data = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    if not isinstance(data, dict) or 'hyper_parameters' not in data or 'state_dict' not in data:
        raise ValueError('National checkpoint must be a BONSAI Lightning pretraining checkpoint')
    stage = (data['hyper_parameters'].get('checkpoint_metadata') or {}).get('training_stage')
    if stage in {'external_encoder_export', 'domain_adaptive_pretraining'}:
        raise ValueError(f'Supply the raw national pretraining checkpoint, not a {stage} artifact')
    architecture = resolve_source_encoder_config(data['hyper_parameters'], source_rope_layout)
    epochs, epochs_source = recorded_epochs(path, data)
    record = dict(path=str(Path(path).resolve()), sha256=sha(path),
                  completed_epochs=epochs, epochs_source=epochs_source,
                  global_step=None if data.get('global_step') is None else int(data['global_step']),
                  architecture={k: architecture.get(k) for k in ARCHITECTURE},
                  vocabulary_rows=int(code_rows(data['state_dict'])))
    del data
    return record


def export_identity(path):
    """Exported (remapped) encoder: metadata and saved architecture."""
    import torch
    from bonsai.functional.checkpointing import get_saved_encoder_config
    data = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    metadata = data['hyper_parameters'].get('checkpoint_metadata') or {}
    if metadata.get('training_stage') != 'external_encoder_export':
        raise ValueError(f'Not an audited external encoder export: {path}')
    identity = dict(path=str(Path(path).resolve()), sha256=sha(path),
                    architecture=get_saved_encoder_config(data['hyper_parameters']),
                    transfer=metadata.get('source_pretraining_transfer') or {},
                    seed=metadata.get('local_token_initialization_seed'))
    del data
    return identity


def check_national_compatibility(reference, candidate, reference_vocab, candidate_vocab,
                                 expected_epochs=EXPECTED_EPOCHS, reference_raw=None):
    """Refuse unless the new national checkpoint can stand in for the epoch-10 one.

    ``reference`` is the epoch-10 export identity (architecture + transfer report),
    ``candidate`` the raw new checkpoint record; vocabularies are token-to-ID maps.
    """
    problems = []
    for key in ARCHITECTURE:
        if reference['architecture'].get(key) != candidate['architecture'].get(key):
            problems.append(f'{key}: epoch10={reference["architecture"].get(key)!r} '
                            f'new={candidate["architecture"].get(key)!r}')
    if reference_vocab != candidate_vocab:
        problems.append('source vocabulary token-to-ID mapping differs from the epoch-10 national vocabulary')
    size = reference['transfer'].get('source_vocabulary_size')
    if size is not None and int(size) != len(candidate_vocab):
        problems.append(f'source vocabulary size {len(candidate_vocab)} != epoch10 {size}')
    if candidate['vocabulary_rows'] != len(candidate_vocab):
        problems.append(f'code-embedding rows {candidate["vocabulary_rows"]} != vocabulary size {len(candidate_vocab)}')
    if reference_raw is not None:
        if reference_raw['vocabulary_rows'] != candidate['vocabulary_rows']:
            problems.append('code-embedding rows differ from the raw epoch-10 national checkpoint')
        if reference_raw['architecture'] != candidate['architecture']:
            problems.append('architecture differs from the raw epoch-10 national checkpoint')
    if candidate['completed_epochs'] != expected_epochs:
        problems.append(f'checkpoint records {candidate["completed_epochs"]} completed epochs, expected {expected_epochs}')
    if candidate['sha256'] == reference['transfer'].get('checkpoint_sha256'):
        problems.append('new checkpoint is the epoch-10 national checkpoint')
    if problems:
        raise ValueError('National-20 checkpoint is incompatible: ' + '; '.join(problems))
    return dict(status='compatible', architecture=candidate['architecture'],
                vocabulary_size=len(candidate_vocab), completed_epochs=candidate['completed_epochs'])


def check_export_matches(reference, candidate, reference_vocab, candidate_vocab, raw_sha):
    """The national-20 export must be the epoch-10 export's twin except for weights."""
    problems = []
    if reference['architecture'] != candidate['architecture']:
        problems.append('exported architecture differs')
    for key in ('target_vocabulary_sha256', 'source_vocabulary_sha256', 'target_vocabulary_size',
                'source_vocabulary_size', 'matched_tokens', 'new_local_tokens', 'rope_interleaved'):
        if reference['transfer'].get(key) != candidate['transfer'].get(key):
            problems.append(f'transfer {key} differs')
    if reference.get('seed') != candidate.get('seed'):
        problems.append('local-token initialization seed differs')
    if reference_vocab != candidate_vocab:
        problems.append('exported vocabulary mapping differs')
    if candidate['transfer'].get('checkpoint_sha256') != raw_sha:
        problems.append('export was not made from the supplied national-20 checkpoint')
    if problems:
        raise ValueError('National-20 export does not match the epoch-10 export: ' + '; '.join(problems))


def export_national(raw, source_vocab, reference, output, source_rope_layout=None):
    """Same export call as the epoch-10 encoder (paper_experiments export-external)."""
    from bonsai.run.export_external_encoder import export_external_encoder
    output = Path(output)
    if (output/'encoder.ckpt').is_file():
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f'.{output.name}.{os.getpid()}.writing')
    export_external_encoder(raw, source_vocab, reference['transfer']['target_vocabulary'], temporary,
                            seed=int(reference['seed'] if reference.get('seed') is not None else 42),
                            source_rope_layout=source_rope_layout)
    temporary.replace(output)
    return output


# ── Registered references ─────────────────────────────────────────────────

def verified_plan(root):
    plan = read(Path(root)/'queue_plan.yaml')
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('Frozen recovery bundle changed')
    if sha(Path(plan['analyses'])) != plan['analyses_sha256']:
        raise ValueError('Registered analysis inventory changed')
    return plan


def find_bundle_row(config_sha, national_root):
    national_root = Path(national_root)
    preferred = [national_root/'direct_fits/bundle.json']
    candidates = [p for p in preferred if p.is_file()] or sorted(national_root.rglob('bundle.json'))
    for manifest_path in candidates:
        manifest = json.loads(manifest_path.read_text())
        rows = [r for r in manifest.get('runs', []) if r['config_sha256'] == config_sha]
        if rows:
            return manifest_path.parent, rows[0]
    raise ValueError(f'No frozen national bundle row with config sha {config_sha}')


def reference_national_fit(root, plan, model, national_root):
    """The registered seed-42 J_E/R_E fit bound by the recovery's analysis inventory."""
    declarations = [d for source in read(plan['analyses']) for d in source['artifacts']
                    if d['artifact']['model'] == model and int(d['artifact'].get('seed', 42)) == 42
                    and d['artifact'].get('split') in SPLITS and not d['artifact'].get('model_alias')]
    if {d['artifact']['split'] for d in declarations} != set(SPLITS):
        raise ValueError(f'Registered inventory lacks seed-42 tuning and held-out {model} forecasts')
    found = set()
    for declaration in declarations:
        if declaration.get('action') == 'replace':
            job = plan['jobs'][declaration['job']]
            bundle, row = Path(plan['bundle']), job['row']
            runs = Path(root)/'neural_runs'
        else:
            marker = Path(declaration['artifact']['path']).parent/'evaluation_complete.json'
            if not marker.is_file():
                raise FileNotFoundError(marker)
            config_sha = json.loads(marker.read_text())['inputs']['config_sha256']
            bundle, row = find_bundle_row(config_sha, national_root)
            runs = Path(national_root)/'neural_runs'
        found.add((str(bundle), row['config_path'], row['config_sha256'], str(runs/row['run_directory'])))
    if len(found) != 1:
        raise ValueError(f'Registered {model} forecasts come from {len(found)} different fits')
    bundle, config_path, config_sha, run = found.pop()
    path = Path(bundle)/config_path
    if sha(path) != config_sha:
        raise ValueError(f'Registered {model} config changed: {path}')
    config = read(path)
    if model == 'J_E' and config.get('competing_risk', {}).get('readout_mode', 'shared') != 'shared':
        raise ValueError('J_E reference is not the shared-readout joint model')
    if model == 'R_E' and config.get('competing_risk', {}).get('readout_mode', 'shared') == 'shared':
        raise ValueError('R_E reference is not the OPERA (outcome-attention) design')
    return dict(model=model, config_path=str(path), config_sha256=config_sha, run=run, origin='E'), config


# ── Queue roots (one per family) ──────────────────────────────────────────

def write_queue(base, entries, specifications, settings):
    from opera.run.prepare_paper_run_bundle import write_bundle
    bundle = base/'bundle'
    if (bundle/'bundle.json').is_file():
        manifest = json.loads((bundle/'bundle.json').read_text())
        expected = {e['source_id']: e['config'] for e in entries}
        actual = {r['source_id']: read(bundle/r['config_path']) for r in manifest['runs']}
        if expected != actual:
            raise ValueError(f'National-20 add-on changed; do not overwrite its fits: {bundle}')
    else:
        manifest = write_bundle(entries, bundle, provenance=dict(scope=SCOPE))
    for row in manifest['runs']:
        if sha(bundle/row['config_path']) != row['config_sha256']:
            raise ValueError('National-20 add-on config changed')
        specifications[row['source_id']]['row'] = row
    for key, spec in specifications.items():
        immutable(base/'jobs'/f'{key}.yaml', spec)
    immutable(base/'queue_plan.yaml', dict(bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'),
                                            jobs=specifications, settings=settings))


def job_entry(alias, origin, candidate, reference, epochs, dependencies=()):
    key = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()
    entry = dict(name=f'seed42/{origin}/{alias}', phase='supervision', origin=origin, seed=42,
                 condition={}, config=candidate, recovery_models=[alias], source_id=key)
    spec = dict(family='national20', models=[alias], splits=list(SPLITS), removal_splits=[],
                pretraining_epochs=epochs, priority=-1, dependencies=list(dependencies),
                source_config=reference['config_path'], source_config_sha256=reference['config_sha256'],
                reference_model=reference['model'])
    return key, entry, spec


# ── Stage 1: prepare ──────────────────────────────────────────────────────

def prepare(root, checkpoint, source_vocab=None, source_rope_layout=None,
            national_root=DEFAULT_NATIONAL_ROOT, expected_epochs=EXPECTED_EPOCHS, declared_epochs=None):
    from opera.run.prepare_cutoff_recovery import NATIONAL_SHA
    root = Path(root).resolve()
    if checkpoint is None:
        raise ValueError('Supply the national-20 checkpoint (--checkpoint or OPERA_NATIONAL20_CKPT)')
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    plan = verified_plan(root)
    references, sources = {}, {}
    for model in NATIONAL:
        references[model], sources[model] = reference_national_fit(root, plan, model, national_root)
    encoders = {str(Path(sources[m]['dapt_ckpt']).resolve()) for m in NATIONAL}
    if len(encoders) != 1:
        raise ValueError('Registered J_E and R_E use different national encoders')
    old_export_path = Path(encoders.pop())
    if sha(old_export_path) != NATIONAL_SHA:
        raise ValueError('Registered national encoder (dapt_ckpt) is not the verified epoch-10 export')
    old_export = export_identity(old_export_path)
    transfer = old_export['transfer']
    source_vocab = Path(source_vocab or transfer.get('source_vocabulary') or '')
    if not source_vocab.is_file():
        raise FileNotFoundError(f'National source vocabulary not found: {source_vocab}; pass --source-vocab')
    old_raw = None
    old_raw_path = Path(transfer.get('checkpoint') or '')
    if old_raw_path.is_file() and sha(old_raw_path) == transfer.get('checkpoint_sha256'):
        old_raw = national_checkpoint_record(old_raw_path, source_rope_layout)
    reference_vocab = load_vocabulary(transfer['source_vocabulary']) if Path(
        transfer.get('source_vocabulary') or '').is_file() else None
    candidate_vocab = load_vocabulary(source_vocab)
    if reference_vocab is None:
        if sha(source_vocab) != transfer.get('source_vocabulary_sha256'):
            raise ValueError('Epoch-10 source vocabulary unavailable and the supplied one differs from its hash')
        reference_vocab = candidate_vocab
    record = national_checkpoint_record(checkpoint, source_rope_layout)
    if record['completed_epochs'] is None:
        # Weights-only export without trainer state or metadata: the epoch count cannot be
        # read from the file. Accept it only when stated explicitly, and record it as declared.
        if declared_epochs is None:
            raise ValueError('The checkpoint records no completed epochs (no trainer state or metadata). '
                             'Confirm the count with whoever trained it and pass --declared-epochs N; '
                             'the receipt records it as declared, not read from the file.')
        record.update(completed_epochs=int(declared_epochs), epochs_source='declared')
    elif declared_epochs is not None and int(declared_epochs) != record['completed_epochs']:
        raise ValueError(f'--declared-epochs {declared_epochs} contradicts the checkpoint '
                         f'({record["completed_epochs"]} completed epochs, {record["epochs_source"]})')
    compatibility = check_national_compatibility(old_export, record, reference_vocab, candidate_vocab,
                                                 expected_epochs, old_raw)
    output = export_directory(root)
    export_national(checkpoint, source_vocab, old_export, output, source_rope_layout)
    new_export = export_identity(output/'encoder.ckpt')
    check_export_matches(old_export, new_export, load_vocabulary(old_export_path.parent/'vocabulary.pt'),
                         load_vocabulary(output/'vocabulary.pt'), record['sha256'])
    base = directory(root)/'national_fits'
    entries, specifications, fits = [], {}, []
    for model, alias in NATIONAL.items():
        candidate = national_recipe(sources[model], output/'encoder.ckpt')
        key, entry, spec = job_entry(alias, references[model]['origin'], candidate, references[model], expected_epochs)
        entries.append(entry)
        specifications[key] = spec
        fits.append(dict(model=alias, reference_model=model, reference_config=references[model]['config_path'],
                         reference_config_sha256=references[model]['config_sha256'],
                         reference_run=references[model]['run'], queue_root=str(base), job=key,
                         changes=sorted('.'.join(p) for p in changed_paths(sources[model], candidate))))
    write_queue(base, entries, specifications,
                'Registered seed-42 J_E/R_E recipes; national encoder checkpoint changed only')
    receipt = dict(scope=SCOPE, recovery_plan_sha256=sha(root/'queue_plan.yaml'),
                   prespecification='docs/NATIONAL20_CHECK_20261130.md',
                   national20=dict(record, source_vocabulary=str(source_vocab),
                                   source_vocabulary_sha256=sha(source_vocab),
                                   source_rope_layout=source_rope_layout, compatibility=compatibility),
                   national10=dict(export=old_export_path.__str__(), export_sha256=old_export['sha256'],
                                   raw_checkpoint=transfer.get('checkpoint'),
                                   raw_checkpoint_sha256=transfer.get('checkpoint_sha256'),
                                   raw_completed_epochs=None if old_raw is None else old_raw['completed_epochs']),
                   export=dict(path=new_export['path'], sha256=new_export['sha256'],
                               vocabulary=str(output/'vocabulary.pt'),
                               target_vocabulary=new_export['transfer'].get('target_vocabulary'),
                               target_vocabulary_sha256=new_export['transfer'].get('target_vocabulary_sha256'),
                               matched_tokens=new_export['transfer'].get('matched_tokens')),
                   fits=fits, lock='Exploratory; cannot replace R_EA as OPERA (lock sections 4/4b)')
    immutable(directory(root)/'manifest.yaml', receipt)
    return receipt


def registry(root, name='manifest.yaml'):
    path = directory(root)/name
    if not path.is_file():
        return None
    receipt = read(path)
    if receipt['recovery_plan_sha256'] != sha(Path(root)/'queue_plan.yaml'):
        raise ValueError('National-20 registry belongs to another recovery queue')
    return receipt


def fit_details(reference):
    base = Path(reference['queue_root'])
    plan = read(base/'queue_plan.yaml')
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('National-20 bundle changed')
    job = plan['jobs'][reference['job']]
    path = Path(plan['bundle'])/job['row']['config_path']
    if sha(path) != job['row']['config_sha256']:
        raise ValueError('National-20 config changed')
    return base, job, path, read(path)


def national_ready(receipt, config):
    path = Path(config['dapt_ckpt'])
    return path.is_file() and str(path) == receipt['export']['path'] and sha(path) == receipt['export']['sha256']


# ── Stage 3: optional adaptation ──────────────────────────────────────────

def prepare_adapted(root):
    """DAPT config of the national-20 encoder and the adapted fit clones (no training)."""
    from opera.run.cutoff_recovery_epoch20 import reference_job
    from opera.run.prepare_cutoff_recovery import NATIONAL_SHA
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        raise ValueError('Run prepare first')
    plan = verified_plan(root)
    preparation = read(root/'encoder_preparation.yaml')['adapted']
    source_path = root/'adapted/config.yaml'
    if sha(source_path) != preparation['new_config_sha256']:
        raise ValueError('Corrected adaptation config changed')
    source = read(source_path)
    initial = Path(source['paths']['initialization_ckpt']).resolve()
    if str(initial) != receipt['national10']['export'] or sha(initial) != NATIONAL_SHA:
        raise ValueError('Corrected adaptation did not start from the epoch-10 national export J_E uses')
    new_vocab = Path(receipt['export']['vocabulary'])
    if load_vocabulary(source['paths']['initialization_vocab']) != load_vocabulary(new_vocab):
        raise ValueError('National-20 export vocabulary differs from the adaptation initialization vocabulary')
    candidate = dapt_recipe(source, receipt['export']['path'], new_vocab)
    target = dapt_directory(root)
    immutable(target/'config.yaml', candidate)
    milestone = milestone_path(root)
    base = directory(root)/'adapted_fits'
    entries, specifications, fits = [], {}, []
    for model, alias in ADAPTED.items():
        digest, job = reference_job(plan, model)
        path = Path(plan['bundle'])/job['row']['config_path']
        if sha(path) != job['row']['config_sha256']:
            raise ValueError(f'Corrected {model} config changed')
        reference_config = read(path)
        if Path(reference_config['dapt_ckpt']).resolve() != (root/'adapted/pretraining/version_0'/MILESTONE).resolve():
            raise ValueError(f'Corrected {model} does not use the corrected epoch-10 adapted encoder')
        if sha(reference_config['paper_run']['direct_external_checkpoint']) != NATIONAL_SHA:
            raise ValueError(f'Corrected {model} direct-export provenance is not the epoch-10 national export')
        candidate_fit = adapted_recipe(reference_config, milestone, receipt['export']['path'])
        reference = dict(model=model, config_path=str(path), config_sha256=job['row']['config_sha256'])
        key, entry, spec = job_entry(alias, job['row']['origin'], candidate_fit, reference, REFERENCE_EPOCHS)
        spec['reference_job'] = digest
        entries.append(entry)
        specifications[key] = spec
        fits.append(dict(model=alias, reference_model=model, reference_config=str(path),
                         reference_config_sha256=job['row']['config_sha256'], reference_job=digest,
                         queue_root=str(base), job=key,
                         changes=sorted('.'.join(p) for p in changed_paths(reference_config, candidate_fit))))
    write_queue(base, entries, specifications,
                'Corrected J_EA/R_EA recipes; adapted encoder from the national-20 export only')
    adapted = dict(scope=SCOPE + '; optional adaptation stage',
                   recovery_plan_sha256=sha(root/'queue_plan.yaml'),
                   dapt=dict(source_config=str(source_path), source_config_sha256=sha(source_path),
                             config=str(target/'config.yaml'), config_sha256=sha(target/'config.yaml'),
                             changes=sorted('.'.join(p) for p in changed_paths(source, candidate)),
                             milestone=str(milestone), planned_epochs=int(candidate['training']['epochs']),
                             used_epochs=REFERENCE_EPOCHS),
                   fits=fits,
                   naming='N = adapted from the national-20 encoder; J_EA_epoch20/R_EA_epoch20 are 20 adaptation '
                          'epochs from the national-10 encoder')
    immutable(directory(root)/'adapted_manifest.yaml', adapted)
    return adapted


def dapt_guards(root, adapted):
    """The run_cutoff_recovery_encoder.sh preflight, for the national-20 adaptation."""
    from opera.run.prepare_cutoff_recovery import resolved
    target = dapt_directory(root)
    config_path = target/'config.yaml'
    if sha(config_path) != adapted['dapt']['config_sha256']:
        raise ValueError('National-20 adaptation config changed')
    cfg = read(config_path)
    preparation = read(Path(root)/'encoder_preparation.yaml')['adapted']
    for field, item in preparation['inputs'].items():
        stat = Path(item['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (item['bytes'], item['mtime_ns']):
            raise ValueError(f'Adaptation input changed since the corrected adaptation: {field}')
    for field, key in (('population', 'population'), ('vocabulary', 'vocab')):
        if sha(Path(cfg['paths'][key])) != preparation[f'{field}_sha256']:
            raise ValueError(f'{field} changed since the corrected adaptation')
    if cfg['training']['cutoff_date'] != dict(year=2022, month=1, day=1) or not cfg['training'].get('recovery_cutoff_audit'):
        raise ValueError('Missing audited cutoff')
    if cfg['paths'].get('ckpt_path'):
        raise ValueError('Do not resume another release')
    manifest = read(directory(root)/'manifest.yaml')
    if sha(Path(cfg['paths']['initialization_ckpt'])) != manifest['export']['sha256']:
        raise ValueError('National-20 export changed')
    saved = target/'pretraining/hydra/config.yaml'
    if saved.exists():
        old = resolved(saved)
        for section in ('model', 'paths', 'training'):
            if old[section] != cfg[section]:
                raise ValueError(f'Saved national-20 adaptation {section} differs')


def milestone_ready(root):
    path = milestone_path(root)
    return path.is_file() and (path.parent/'cutoff_audit.json').is_file()


def stop_group(process, grace=180):
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 30)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def run_dapt(root, *, full=False, poll_seconds=60):
    """Train the adaptation; by default stop once the epoch-10 milestone is published.

    The learning-rate schedule is warm-up then constant and does not depend on the
    planned epoch count, so epochs 1-10 are those of the corrected adaptation.
    """
    root = Path(root).resolve()
    adapted = prepare_adapted(root)  # idempotent; re-verifies the derivation
    target = dapt_directory(root)
    if milestone_ready(root) and not full:
        return finish_dapt(root, adapted, stopped_at_milestone=None)
    dapt_guards(root, adapted)
    claim = target/'encoder.claim'
    try:
        claim.mkdir()
    except FileExistsError:
        raise RuntimeError(f'National-20 adaptation already claimed; inspect {claim} before restarting')
    (claim/'owner').write_text(f'{socket.gethostname()} {os.getpid()}\n')
    started = time.time()
    stopped = False
    try:
        command = [sys.executable, '-u', '-m', 'bonsai.run.pretrain', '--config-path', str(target),
                   '--config-name', 'config', f'hydra.run.dir={target/"pretraining"}']
        with (target/'dapt.log').open('a') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    if not full and milestone_ready(root):
                        print('Epoch-10 milestone published; stopping the adaptation (epochs 11-20 not used)', flush=True)
                        stop_group(process)
                        stopped = True
                        break
                    time.sleep(poll_seconds)
            finally:
                if process.poll() is None and not stopped:
                    stop_group(process)
        if not stopped and process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        (claim/'owner').unlink(missing_ok=True)
        claim.rmdir()
    if not milestone_ready(root):
        raise RuntimeError(f'Adaptation ended without the epoch-10 milestone: {target/"dapt.log"}')
    return finish_dapt(root, adapted, stopped_at_milestone=stopped, wall_seconds=time.time() - started)


def finish_dapt(root, adapted, stopped_at_milestone, wall_seconds=None):
    import torch
    path = milestone_path(root)
    target = dapt_directory(root)
    receipt_path = target/'dapt_receipt.json'
    if receipt_path.is_file():
        return json.loads(receipt_path.read_text())
    data = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    metadata = data['hyper_parameters'].get('checkpoint_metadata') or {}
    transfer = metadata.get('source_pretraining_transfer') or {}
    manifest = read(directory(root)/'manifest.yaml')
    if transfer.get('checkpoint_sha256') != manifest['export']['sha256']:
        raise ValueError('Adapted milestone was not initialized from the national-20 export')
    if metadata.get('training_stage') != 'domain_adaptive_pretraining' or int(data.get('epoch', -1)) + 1 != REFERENCE_EPOCHS:
        raise ValueError('Adapted milestone is not a completed epoch-10 adaptation checkpoint')
    audit = json.loads((path.parent/'cutoff_audit.json').read_text())
    receipt = dict(milestone=str(path), sha256=sha(path), completed_epochs=REFERENCE_EPOCHS,
                   cutoff_audit=audit.get('status'), exclusive_cutoff=audit.get('exclusive_cutoff'),
                   stopped_at_milestone=stopped_at_milestone, wall_seconds=wall_seconds,
                   approx_ten_epoch_seconds=path.stat().st_mtime - (path.parent/'cutoff_audit.json').stat().st_mtime)
    del data
    receipt_path.write_text(json.dumps(receipt, indent=2))
    return receipt


# ── Fits (national and adapted) ───────────────────────────────────────────

def fit_states(fits, ready):
    records = []
    for reference in fits:
        base, job, _, config = fit_details(reference)
        run = base/'neural_runs'/job['row']['run_directory']
        state = ('evaluated' if completed(base, reference['job'], job) else
                 'claimed_check_heartbeat' if (run/'.worker_claim.json').exists() else
                 'failed_needs_inspection' if (run/'worker_failed.json').is_file()
                 and read(run/'worker_failed.json').get('attempts', 0) >= 2 else
                 'ready' if ready(config) else 'waiting_for_encoder')
        records.append(dict(model=reference['model'], status=state, run=str(run)))
    return records


def try_fits(fits, ready, worker, label, models=None):
    """One fit through the normal claim/receipt path; concurrent workers cannot duplicate."""
    from opera.run.paper_worker import Claim, record_attempt, record_failure, now
    for reference in fits:
        if models and reference['model'] not in models:
            continue
        base, job, _, config = fit_details(reference)
        digest = reference['job']
        if completed(base, digest, job) or not ready(config):
            continue
        run = base/'neural_runs'/job['row']['run_directory']
        run.mkdir(parents=True, exist_ok=True)
        failed = run/'worker_failed.json'
        if failed.is_file() and read(failed).get('attempts', 0) >= 2:
            raise RuntimeError(f'{label} fit needs inspection: {run/"recovery_job.log"}')
        claim = Claim(run, worker, 60)
        if not claim.acquire():
            continue
        started, status = now(), 'failed'
        try:
            if not completed(base, digest, job):
                print(f'{label} FIT {reference["model"]}: {run}', flush=True)
                with (run/'recovery_job.log').open('a') as log:
                    subprocess.run([sys.executable, '-u', '-m', 'opera.run.cutoff_recovery_worker', 'one-job',
                                    '--root', str(base), '--job', digest], check=True,
                                   stdout=log, stderr=subprocess.STDOUT)
            if not completed(base, digest, job):
                raise RuntimeError(f'{label} fit exited without verified evaluations')
            status = 'evaluated'
            failed.unlink(missing_ok=True)
        except Exception as error:
            record_failure(run, worker, error)
            raise
        finally:
            record_attempt(run, worker, started, status)
            claim.release()
        return 'processed'
    return 'nothing_claimable'


def fit_loop(fits, ready, label, *, models=None, wait_hours=48, poll_seconds=60):
    worker = f'{socket.gethostname()}-{os.getpid()}'
    deadline = time.monotonic() + wait_hours*3600
    while True:
        records = [r for r in fit_states(fits, ready) if not models or r['model'] in models]
        if all(r['status'] == 'evaluated' for r in records):
            return records
        if any(r['status'] == 'failed_needs_inspection' for r in records):
            raise RuntimeError(f'{label} fit needs inspection: {records}')
        if try_fits(fits, ready, worker, label, models) == 'processed':
            continue
        if time.monotonic() > deadline:
            raise TimeoutError(f'{label} wait limit reached; checkpoints retained: {records}')
        print(json.dumps(records), flush=True)
        time.sleep(poll_seconds)


def national_fits(root):
    receipt = registry(root)
    if receipt is None:
        raise ValueError('Run prepare first')
    return receipt['fits'], lambda config: national_ready(receipt, config)


def adapted_fits(root):
    adapted = registry(root, 'adapted_manifest.yaml')
    if adapted is None:
        raise ValueError('Run the optional dapt stage first')
    return adapted['fits'], encoder_ready


# ── Status and runtimes ───────────────────────────────────────────────────

def reference_runtimes(root, receipt=None, adapted=None):
    """Measured wall time of the reference fits/adaptation, when their records exist."""
    from opera.run.cutoff_recovery_eta import completing_attempt_seconds
    root = Path(root)
    result = {}
    plan = read(root/'queue_plan.yaml')
    for model in ('J_EA', 'R_EA'):
        try:
            from opera.run.cutoff_recovery_epoch20 import reference_job
            _, job = reference_job(plan, model)
        except (ValueError, KeyError):
            continue
        seconds = completing_attempt_seconds(root/'neural_runs'/job['row']['run_directory']/'worker_attempts.jsonl',
                                             {'evaluated'})
        result[f'{model}_fit_and_evaluation_hours'] = None if seconds is None else round(seconds/3600, 2)
    for fit in (receipt or {}).get('fits', []):
        seconds = completing_attempt_seconds(Path(fit['reference_run'])/'worker_attempts.jsonl',
                                             {'evaluated', 'completed', 'trained'})
        result[f'{fit["reference_model"]}_fit_hours'] = None if seconds is None else round(seconds/3600, 2)
    milestone = root/'adapted/pretraining/version_0'/MILESTONE
    audit = milestone.parent/'cutoff_audit.json'
    if milestone.is_file() and audit.is_file():
        result['corrected_adaptation_first_10_epochs_hours'] = round(
            (milestone.stat().st_mtime - audit.stat().st_mtime)/3600, 2)
    return result


def analysis_directory(root, scope):
    return directory(root)/f'analysis_{scope}'


def status(root):
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        return dict(status='not_prepared', scope=SCOPE)
    adapted = registry(root, 'adapted_manifest.yaml')
    report = dict(scope=SCOPE, national20=dict(sha256=receipt['national20']['sha256'],
                                               completed_epochs=receipt['national20']['completed_epochs']),
                  fits=fit_states(receipt['fits'], lambda c: national_ready(receipt, c)))
    if adapted is None:
        report['dapt'] = 'not_started (optional)'
    else:
        claim = dapt_directory(root)/'encoder.claim'
        report['dapt'] = ('milestone_ready' if milestone_ready(root) else
                          'running_or_stale_claim' if claim.exists() else 'prepared_not_running')
        report['adapted_fits'] = fit_states(adapted['fits'], encoder_ready)
    for scope in ('core', 'with_adapted'):
        manifest = analysis_directory(root, scope)/'results/analysis_manifest.json'
        report[f'analysis_{scope}'] = 'complete' if manifest.is_file() else (
            'prepared' if (analysis_directory(root, scope)/'analysis.yaml').is_file() else 'pending')
    archive = directory(root)/'download_national20_check.zip'
    report['download'] = str(archive) if archive.is_file() else None
    try:
        report['reference_runtimes'] = reference_runtimes(root, receipt, adapted)
    except Exception as error:  # noqa: BLE001 - informative only
        report['reference_runtimes'] = f'unavailable: {error}'
    return report


# ── Stage 5: results ──────────────────────────────────────────────────────

def contrast_family(adapted=False):
    """Pre-specified contrasts (docs/NATIONAL20_CHECK_20261130.md)."""
    contrasts = {
        'NATIONAL20_MINUS_10_JOINT': 'gain(J_E_epoch20,J_E)',
        'NATIONAL20_MINUS_10_OPERA': 'gain(R_E_epoch20,R_E)',
        'NATIONAL20_VS_ADAPTED_JOINT': 'gain(J_E_epoch20,J_EA)',
        'NATIONAL20_VS_ADAPTED_OPERA': 'gain(R_E_epoch20,R_EA)',
        'ARCHITECTURE_NATIONAL20': 'gain(R_E_epoch20,J_E_epoch20)',
        # Registered context recomputed in the same bootstrap.
        'ARCHITECTURE_NATIONAL10': 'gain(R_E,J_E)',
        'ADAPTATION_J': 'gain(J_EA,J_E)',
        'ADAPTATION_OPERA': 'gain(R_EA,R_E)',
        'ARCH_GAIN_CHANGE_NATIONAL': 'gain(R_E_epoch20,J_E_epoch20)-gain(R_E,J_E)',
    }
    for model in ('J_E_epoch20', 'R_E_epoch20'):
        for baseline in CONTEXT:
            contrasts[f'{model}_VS_{baseline}'] = f'gain({model},{baseline})'
    if adapted:
        contrasts.update({
            'ADAPTATION_AT_NATIONAL20_JOINT': 'gain(J_EA_epoch20N,J_E_epoch20)',
            'ADAPTATION_AT_NATIONAL20_OPERA': 'gain(R_EA_epoch20N,R_E_epoch20)',
            'ADAPTED_N20_MINUS_N10_JOINT': 'gain(J_EA_epoch20N,J_EA)',
            'ADAPTED_N20_MINUS_N10_OPERA': 'gain(R_EA_epoch20N,R_EA)',
            'ARCHITECTURE_ADAPTED_N20': 'gain(R_EA_epoch20N,J_EA_epoch20N)',
            'ADAPTATION_GAIN_CHANGE_OPERA': 'gain(R_EA_epoch20N,R_E_epoch20)-gain(R_EA,R_E)',
            'R_EA_epoch20N_VS_XP': 'gain(R_EA_epoch20N,XP)',
            'R_EA_epoch20N_VS_X': 'gain(R_EA_epoch20N,X)',
        })
    return contrasts


CALIBRATION_PAIRS = (('J_E_epoch20', 'J_E'), ('R_E_epoch20', 'R_E'), ('J_E_epoch20', 'J_EA'),
                     ('R_E_epoch20', 'R_EA'))
ADAPTED_CALIBRATION_PAIRS = (('J_EA_epoch20N', 'J_EA'), ('R_EA_epoch20N', 'R_EA'),
                             ('R_EA_epoch20N', 'R_E_epoch20'))


def effective_strata(config):
    return config.get('cell_summary_strata') or list(dict.fromkeys(
        ['support_bin', 'outcome_family', 'endpoint_group', 'cohort', *config.get('cell_groups', {})]))


def base_recipe(root):
    """Registered paper_registered_01 settings, checked against core_damage like paper_addons."""
    base = read(Path(root)/'analyses'/BASE_RECIPE/'analysis.yaml')
    core = Path(root)/'analyses/core_damage/analysis.yaml'
    if core.is_file():
        core = read(core)
        for key in ('estimand', 'bootstrap_replicates', 'bootstrap_seed', 'bootstrap_method'):
            if core.get(key) != base.get(key):
                raise ValueError(f'core_damage and {BASE_RECIPE} differ in {key}')
    if int(base.get('bootstrap_replicates', 1000)) != 1000:
        raise ValueError('Registered contrasts use B=1000 paired patient replicates')
    missing = [s for s in REQUIRED_STRATA if s not in effective_strata(base)]
    if missing:
        raise ValueError(f'{BASE_RECIPE} summaries lack required strata {missing}; inspect before running')
    return base


def prepare_analysis(root, scope='auto'):
    from opera.run.cutoff_recovery_results import rebound_artifacts, deduplicate_artifacts
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        return dict(status='not_prepared')
    adapted = registry(root, 'adapted_manifest.yaml')
    if scope == 'auto':
        scope = 'with_adapted' if adapted is not None else 'core'
    if scope == 'with_adapted' and adapted is None:
        raise ValueError('Adapted stage not prepared; use --scope core')
    references = list(receipt['fits']) + (list(adapted['fits']) if scope == 'with_adapted' else [])
    pending = [r['model'] for r in references if not completed(Path(r['queue_root']), r['job'], fit_details(r)[1])]
    if pending:
        return dict(status='waiting', scope=scope, models=pending)
    plan = verified_plan(root)
    wanted = {'J_E', 'R_E', 'J_EA', 'R_EA', *CONTEXT}
    declarations = [d for source in read(plan['analyses']) for d in source['artifacts']
                    if d['artifact']['model'] in wanted and int(d['artifact'].get('seed', 42)) == 42
                    and d['artifact'].get('split') in SPLITS]
    artifacts, _, waiting, _ = rebound_artifacts(root, plan, declarations)
    if waiting:
        return dict(status='waiting', scope=scope, jobs=waiting)
    present = {a['model'] for a in artifacts}
    if not wanted <= present:
        raise ValueError(f'Registered seed-42 predictions missing: {sorted(wanted - present)}')
    config = base_recipe(root)
    # The registered held-out recipe must bind the same forecasts as the rebound inventory.
    for model in wanted:
        registered = {a['path'] for a in config['artifacts'] if a.get('model') == model
                      and a.get('split') == 'held_out' and int(a.get('seed', 42)) == 42 and not a.get('model_alias')}
        rebound = {a['path'] for a in artifacts if a['model'] == model and a['split'] == 'held_out'
                   and not a.get('model_alias')}
        if registered and registered != rebound:
            raise ValueError(f'{BASE_RECIPE} binds different {model} forecasts than the recovery inventory')
    for reference in references:
        base, job, _, _ = fit_details(reference)
        for split in SPLITS:
            templates = [a for a in artifacts if a['model'] == reference['reference_model']
                         and a['split'] == split and not a.get('model_alias')]
            if len(templates) != 1:
                raise ValueError(f'Need one registered {reference["reference_model"]} {split} prediction contract')
            declaration = copy.deepcopy(templates[0])
            declaration.update(model=reference['model'], format='direct_cif', cohort_from_metadata=True,
                               path=str(base/'predictions'/job['row']['run_directory']/split/'direct_cr_predictions.parquet'))
            declaration.pop('model_alias', None)
            if not Path(declaration['path']).is_file():
                raise FileNotFoundError(declaration['path'])
            artifacts.append(declaration)
    contrasts = contrast_family(scope == 'with_adapted')
    output = analysis_directory(root, scope)
    output.mkdir(parents=True, exist_ok=True)
    manifest = read(config['contrast_manifest'])
    manifest['essential_contrasts'] = {'national20_check': contrasts}
    immutable(output/'contrasts.yaml', manifest)
    for key in ('recovery_original_analysis', 'recovery_deferred_models', 'recovery_scope'):
        config.pop(key, None)
    config.update(artifacts=deduplicate_artifacts(artifacts), contrast_manifest=str(output/'contrasts.yaml'),
        extra_contrasts={}, opera_model=None, route_weights=None, design_search=False,
        strategy_candidates=[], clinical_threshold_artifacts=[], identity_date_sensitivity=False,
        stratified_reanalysis={}, patient_groups={}, operating_points={'rules': [], 'pairs': []},
        patient_gain_contrasts=[], contrast_touch_models=sorted(r['model'] for r in references),
        coverage_roster=None, compute_inventory=None)
    immutable(output/'analysis.yaml', config)
    report = dict(status='ready', scope=scope, analysis=str(output/'analysis.yaml'), contrasts=contrasts,
                  base_recipe=str(root/'analyses'/BASE_RECIPE/'analysis.yaml'),
                  estimand=config.get('estimand'), bootstrap_replicates=int(config.get('bootstrap_replicates', 1000)),
                  strata=effective_strata(config))
    immutable(output/'preparation.yaml', report)
    return report


def calibration_by_horizon(results, pairs):
    """Median cell-level calibration slope, O/E and CITL per model, split and horizon over shared cells."""
    import pandas as pd
    frame = pd.read_csv(results/'calibration_summary.csv')
    frame = frame[frame.status.eq('estimated')]
    keys = ['split', 'seed', 'cohort', 'outcome', 'horizon_days']
    metrics = [m for m in ('calibration_slope', 'observed_expected_ratio', 'calibration_in_the_large')
               if m in frame.columns]
    rows = []
    for candidate, reference in pairs:
        a = frame[frame.model.eq(candidate)].set_index(keys)
        b = frame[frame.model.eq(reference)].set_index(keys)
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        a, b = a.loc[common], b.loc[common]
        groups = pd.Series(range(len(common)), index=common)
        for (split, horizon), index in [*groups.groupby(level=['split', 'horizon_days']),
                                        *[((s, 0), part) for s, part in groups.groupby(level='split')]]:
            cells = index.index
            row = dict(model=candidate, reference=reference, split=split, horizon_days=int(horizon),
                       n_cells=len(cells))
            for metric in metrics:
                row[f'model_median_{metric}'] = float(a.loc[cells, metric].median())
                row[f'reference_median_{metric}'] = float(b.loc[cells, metric].median())
                row[f'median_paired_difference_{metric}'] = float((a.loc[cells, metric] - b.loc[cells, metric]).median())
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results/CALIBRATION_TABLE, index=False)
    return table


def results(root, scope='auto'):
    from opera.run.cutoff_recovery_results import run_analysis
    report = prepare_analysis(root, scope)
    print(json.dumps(report, indent=2, default=str), flush=True)
    if report['status'] != 'ready':
        return report
    directory_ = Path(report['analysis']).parent
    try:
        run_analysis(directory_)
    except Exception as error:  # noqa: BLE001 - review plot tables are optional here
        if not (directory_/'results/analysis_manifest.json').is_file():
            raise
        print(f'contrast results complete; review plot tables not built: {error}', flush=True)
    pairs = CALIBRATION_PAIRS + (ADAPTED_CALIBRATION_PAIRS if report['scope'] == 'with_adapted' else ())
    calibration_by_horizon(directory_/'results', pairs)
    package(root)
    return dict(report, status='complete')


# ── Stage 6: package ──────────────────────────────────────────────────────

def _header(path):
    import gzip
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='') as handle:
        return {c.lower().strip() for c in next(csv.reader(handle), [])}


def package(root):
    from opera.evaluation.aggregate_export_files import aggregate_export_paths
    from opera.run.cutoff_recovery_results import AGGREGATES
    from scripts.audit_paper_download_archives import audit_archive
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        raise ValueError('Run prepare first')
    files, scopes = {}, []
    for scope in ('core', 'with_adapted'):
        output = analysis_directory(root, scope)
        results_dir = output/'results'
        if not (results_dir/'analysis_manifest.json').is_file():
            continue
        scopes.append(scope)
        for path in aggregate_export_paths(results_dir, AGGREGATES | {CALIBRATION_TABLE}):
            files[f'{DIRECTORY}/{scope}/{path.name}'] = path
        for name in ('contrasts.yaml', 'preparation.yaml'):
            files[f'{DIRECTORY}/{scope}/{name}'] = output/name
    if not scopes:
        raise ValueError('National-20 analysis not complete; run results first')
    files[f'{DIRECTORY}/manifest.yaml'] = directory(root)/'manifest.yaml'
    for extra in (directory(root)/'adapted_manifest.yaml', dapt_directory(root)/'dapt_receipt.json'):
        if extra.is_file():
            files[f'{DIRECTORY}/{extra.name}'] = extra
    for member, path in files.items():
        if path.suffix in {'.csv', '.gz'} and _header(path) & PATIENT_COLUMNS:
            raise ValueError(f'Patient column in aggregate export: {path}')
    inventory = dict(scope=SCOPE, analyses=scopes, status=status(root),
                     source_sha256={member: sha(path) for member, path in files.items()})
    target = directory(root)/'download_national20_check.zip'
    temporary = target.with_name(f'.{target.name}.{uuid.uuid4().hex}.writing')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for member, path in sorted(files.items()):
            if path.suffix == '.yaml':  # the download audit accepts JSON, not YAML
                archive.writestr(member[:-len('.yaml')] + '.json', json.dumps(read(path), indent=2, default=str))
            else:
                archive.write(path, member)
        archive.writestr(f'{DIRECTORY}/inventory.json', json.dumps(inventory, indent=2, default=str))
    report = audit_archive(temporary)
    if not report['automated_check_passed']:
        raise ValueError(f'Archive requires disclosure review; kept at {temporary}: {report["issues"]}')
    temporary.replace(target)
    print('DOWNLOAD:', target, flush=True)
    return target


def main():
    from dotenv import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['prepare', 'fit', 'dapt', 'fit-adapted', 'status', 'results', 'package'])
    p.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    p.add_argument('--checkpoint', type=Path, default=os.environ.get('OPERA_NATIONAL20_CKPT') or None,
                   help='Raw national-20 BONSAI pretraining checkpoint (default: $OPERA_NATIONAL20_CKPT)')
    p.add_argument('--source-vocab', type=Path, default=os.environ.get('OPERA_NATIONAL20_VOCAB') or None,
                   help='Its national vocabulary (default: the epoch-10 source vocabulary)')
    p.add_argument('--source-rope-layout', choices=['interleaved', 'non_interleaved'],
                   default=os.environ.get('OPERA_NATIONAL20_ROPE_LAYOUT') or None)
    p.add_argument('--national-root', type=Path, default=DEFAULT_NATIONAL_ROOT)
    p.add_argument('--expected-epochs', type=int, default=EXPECTED_EPOCHS)
    p.add_argument('--declared-epochs', type=int,
                   default=int(os.environ['OPERA_NATIONAL20_DECLARED_EPOCHS'])
                   if os.environ.get('OPERA_NATIONAL20_DECLARED_EPOCHS') else None,
                   help='prepare: completed epochs for a checkpoint that does not record them '
                        '(recorded as declared in the receipt)')
    p.add_argument('--model', action='append', help='fit/fit-adapted: only this alias (repeatable)')
    p.add_argument('--full', action='store_true', help='dapt: run all planned epochs instead of stopping at epoch 10')
    p.add_argument('--scope', choices=['auto', 'core', 'with_adapted'], default='auto')
    p.add_argument('--wait-hours', type=float, default=48)
    a = p.parse_args()
    root = a.root.resolve()
    if a.stage == 'prepare':
        print(json.dumps(prepare(root, a.checkpoint, a.source_vocab, a.source_rope_layout,
                                 a.national_root, a.expected_epochs, a.declared_epochs), indent=2, default=str))
    elif a.stage == 'status':
        print(json.dumps(status(root), indent=2, default=str))
    elif a.stage == 'fit':
        fits, ready = national_fits(root)
        print(json.dumps(fit_loop(fits, ready, 'NATIONAL20', models=a.model, wait_hours=a.wait_hours), indent=2))
    elif a.stage == 'dapt':
        print(json.dumps(run_dapt(root, full=a.full), indent=2, default=str))
    elif a.stage == 'fit-adapted':
        fits, ready = adapted_fits(root)
        print(json.dumps(fit_loop(fits, ready, 'NATIONAL20 ADAPTED', models=a.model, wait_hours=a.wait_hours),
                         indent=2))
    elif a.stage == 'results':
        if results(root, a.scope)['status'] != 'complete':
            raise SystemExit(3)
    else:
        package(root)


if __name__ == '__main__':
    main()
