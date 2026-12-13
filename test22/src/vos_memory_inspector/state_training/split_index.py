"""Indexes over published model states, preserving the official video split."""
import hashlib
from itertools import combinations
import json
from pathlib import Path

from .storage import digest, save_json

SPLIT_SCHEMA = 'cmmt.split_state_training_index.v1'
MODEL_IDS = {name: f'sam2.1-{name.replace("_", "-")}'
             for name in ('tiny', 'small', 'base_plus', 'large')}
DIRECTIONS = tuple(combinations(MODEL_IDS, 2))
MODEL_DIRECTIONS = tuple((MODEL_IDS[a], MODEL_IDS[b]) for a, b in DIRECTIONS)


def prepare_indexes(reference_path, catalog_path, output):
    from .data import load_index, read_index, sidecar_hash

    index = load_index(reference_path)
    if not index.official or any('state_files' in entry for entry in index.entries):
        raise ValueError('a legacy official index is required as the split reference')
    reference = read_index(reference_path)
    catalog_path = Path(catalog_path).resolve()
    state_root = catalog_path.parent.parent
    output = Path(output).resolve()
    if output.is_relative_to(state_root):
        raise ValueError('derived indexes must be outside the published state root')

    raw_catalog = catalog_path.read_bytes()
    catalog_sha256 = hashlib.sha256(raw_catalog).hexdigest()
    catalog = json.loads(raw_catalog)
    del raw_catalog
    rows = {}
    for row in catalog:
        case = row.get('case')
        if case is None:
            continue
        case_id = case['case_id']
        if case_id in rows:
            raise ValueError(f'duplicate catalog case: {case_id}')
        rows[case_id] = row

    prepared = []
    for entry in reference['entries']:
        case = entry['case']
        case_id = case['case_id']
        row = rows.get(case_id)
        if not row or not row.get('alignment'):
            raise ValueError(f'missing aligned case in catalog: {case_id}')
        alignment = row['alignment']
        expected = dict(case_id=case_id, video_id=case['video_id'], object_id=int(case['object_id']),
                        switch_runtime_index=entry['runtime_switch_frame'],
                        prompt_runtime_index=entry['runtime_prompt_frame'],
                        memory_policy=entry['memory_policy'])
        if (row['case'] != case or row['source_sha256'] != entry['sha256'] or
                alignment != row['tiny_alignment'] or
                any(alignment.get(k) != v for k, v in expected.items())):
            raise ValueError(f'official index and catalog disagree: {case_id}')

        files = {}
        for model in MODEL_IDS:
            relative = Path(row[model])
            if relative.is_absolute() or '..' in relative.parts or relative.parts[:1] != (model,):
                raise ValueError(f'invalid model state path: {relative}')
            path = state_root / relative
            checksum = sidecar_hash(str(path) + '.sha256')
            if not path.is_file() or not valid_checksum(checksum):
                raise ValueError(f'missing state or invalid checksum: {path}')
            files[model] = dict(path=str(path), sha256=checksum)
        prepared.append((entry, alignment, files))

    paths = {}
    for source, target in DIRECTIONS:
        direction = [MODEL_IDS[source], MODEL_IDS[target]]
        entries = []
        for entry, alignment, files in prepared:
            refs = [files[source], files[target]]
            # Normalization and provenance from the old Base+ tensor are not
            # evidence for a new target. Preflight measures them on this pair.
            selected = {key: entry[key] for key in
                        ('case', 'records', 'valid_indices', 'runtime_switch_frame', 'memory_policy')}
            entries.append(dict(**selected, state_files=refs, alignment=alignment, sha256=digest(refs)))
        payload = dict(schema_version=SPLIT_SCHEMA, state='tensor_validated',
                       model_direction=direction, entries=entries,
                       identity=dict(expected_case_ids=reference['identity']['expected_case_ids'],
                                     reference_index_sha256=index.identity['index_sha256']),
                       catalog_sha256=catalog_sha256)
        payload['content_sha256'] = digest(payload)
        name = f'{source}-to-{target}'
        path = output / name / 'index.json'
        if path.is_file():
            if read_index(path)['content_sha256'] != payload['content_sha256']:
                raise ValueError(f'index inputs changed; choose a new run root: {path}')
        else:
            save_json(path, payload)
        paths[name] = str(path)
    return paths


def valid_checksum(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(character in '0123456789abcdef' for character in value))
