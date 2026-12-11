"""Bind transferred GameIR metadata and complete train/validation header evidence."""
from pathlib import Path, PurePosixPath
import os
from .common import read, sha, object_sha
from .dataset_manifest import inspect_manifest, GAMEIR_PROFILE


RELOCATION_SCHEMA = 'gameir.dataset-relocation.v1'
RELOCATION_FIELDS = {'schema', 'source_prefix', 'runtime_prefix',
    'source_manifest_path', 'runtime_manifest_path', 'source_data_root',
    'runtime_data_root', 'manifest_sha256', 'mapping_sha256'}


def _absolute_path(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError('explicit absolute ' + label + ' required')
    path = Path(value)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError(label + ' must be absolute without parent traversal')
    return path


def _relative_within(path, root, label):
    """Source identities are metadata: never stat their retired filesystem paths."""
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise ValueError(label + ' escapes bound dataset root') from error
    if '..' in relative.parts:
        raise ValueError(label + ' escapes bound dataset root')
    return relative


def _within(path, root, label):
    """Check lexical and resolved runtime confinement without opening pixels."""
    relative = _relative_within(path, root, label)
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(label + ' escapes bound dataset root') from error
    return relative


def resolve_rgb_path(value, paths):
    """Map one original RGB path; source metadata and file identities stay unchanged."""
    path = Path(value)
    if '..' in path.parts:
        raise ValueError('RGB path escapes bound dataset root')
    source = path if path.is_absolute() else paths['source_data_root'] / path
    relative = _relative_within(source, paths['source_data_root'], 'source RGB path')
    runtime = paths['data_root'] / relative
    # Resolve every actual file, including all of its directory symlinks. Only
    # the already-bound root is cached; file paths are never cached across reads.
    try:
        runtime.resolve().relative_to(paths['_canonical_runtime_root'])
    except ValueError as error:
        raise ValueError('runtime RGB path escapes bound dataset root') from error
    return runtime


def resolve_dataset_paths(dataset, relocation=None, *, require_files=False):
    """Resolve unchanged source bytes into an explicitly SHA-bound runtime layout.

    mapping_sha256 is common.object_sha of every relocation field except itself.
    A relocation changes only a common prefix: both manifest and RGB data keep
    their original relative layout. Only train/validation files are inspected.
    """
    source_manifest = Path(dataset['manifest'])
    manifest = source_manifest
    mapping_sha = None
    if relocation is not None:
        if not isinstance(relocation, dict) or set(relocation) != RELOCATION_FIELDS:
            raise ValueError('explicit dataset relocation schema required')
        unsigned = {k:v for k,v in relocation.items() if k != 'mapping_sha256'}
        if (relocation['schema'] != RELOCATION_SCHEMA or
                relocation['mapping_sha256'] != object_sha(unsigned)):
            raise ValueError('dataset relocation mapping SHA/schema mismatch')
        if (relocation['source_manifest_path'] != dataset['manifest'] or
                relocation['source_manifest_path'] != dataset.get('source_manifest_path', dataset['manifest']) or
                relocation['source_data_root'] != dataset.get('data_root') or
                relocation['manifest_sha256'] != dataset['manifest_sha256'] or
                relocation['manifest_sha256'] != dataset.get('source_manifest_sha256', dataset['manifest_sha256'])):
            raise ValueError('dataset relocation differs from bound source manifest/root/SHA')
        source_prefix = _absolute_path(relocation['source_prefix'], 'source prefix')
        runtime_prefix = _absolute_path(relocation['runtime_prefix'], 'runtime prefix')
        source_manifest = _absolute_path(relocation['source_manifest_path'], 'source manifest')
        source_root = _absolute_path(relocation['source_data_root'], 'source data root')
        manifest = _absolute_path(relocation['runtime_manifest_path'], 'runtime manifest')
        runtime_root = _absolute_path(relocation['runtime_data_root'], 'runtime data root')
        common = Path(os.path.commonpath([str(source_root), str(source_manifest.parent)]))
        if (source_prefix == Path(source_prefix.anchor) or runtime_prefix == Path(runtime_prefix.anchor)
                or source_prefix != common):
            raise ValueError('dataset relocation requires the exact common source prefix and a confined runtime prefix')
        source_manifest_relative = _relative_within(source_manifest, source_prefix, 'source manifest')
        source_root_relative = _relative_within(source_root, source_prefix, 'source data root')
        if (manifest != runtime_prefix / source_manifest_relative or
                runtime_root != runtime_prefix / source_root_relative):
            raise ValueError('dataset relocation must preserve manifest and data-root relative layout')
        _within(manifest, runtime_prefix, 'runtime manifest')
        _within(runtime_root, runtime_prefix, 'runtime data root')
        mapping_sha = relocation['mapping_sha256']
    raw, original_root, counts, identity = inspect_manifest(
        manifest, dataset['manifest_sha256'], dataset.get('counts'))
    if relocation is None:
        source_root = runtime_root = original_root
    elif original_root != source_root:
        raise ValueError('unchanged manifest data root differs from relocation source root')
    paths = dict(manifest=manifest, source_manifest=source_manifest,
        source_data_root=source_root, data_root=runtime_root,
        relocation_sha256=mapping_sha, manifest_sha256=identity,
        _canonical_runtime_root=runtime_root.resolve())
    if require_files:
        if not runtime_root.is_dir():
            raise ValueError('runtime dataset root is unavailable: ' + str(runtime_root))
        for row in raw['pairs']:
            if row['split'] == 'test':
                continue
            for key in ('lr', 'hr'):
                path = resolve_rgb_path(row[key], paths)
                if not path.is_file():
                    raise ValueError('runtime train/validation RGB file is unavailable: ' + str(path))
    return paths

def verified_gameir_dataset(evidence_dir):
    base=Path(evidence_dir)
    evidence=read(base/'DATASET_EVIDENCE.json')
    raw, _, counts, identity=inspect_manifest(base/'dataset_manifest.json',evidence['source_manifest_sha256'])
    if raw.get('profile') != GAMEIR_PROFILE or raw.get('data_root') != evidence['data_root']:
        raise ValueError('GameIR source profile/data_root mismatch')
    if counts != evidence['counts']:
        raise ValueError('GameIR evidence counts mismatch')
    headers_path=base/'TRAIN_VALIDATION_HEADERS.json'
    if sha(headers_path) != evidence['header_inventory_sha256']:
        raise ValueError('GameIR header inventory identity mismatch')
    headers=read(headers_path)
    if headers.get('test_assets_opened') is not False or headers.get('pixel_decoding_performed') is not False:
        raise ValueError('header evidence scope mismatch')
    entries=headers['entries']
    rows=[r for r in raw['pairs'] if r['split'] in ('train','validation')]
    if len(entries)!=len(rows) or len(rows)!=evidence['train_validation_pairs_checked']:
        raise ValueError('incomplete GameIR header coverage')
    shapes=set()
    for row,entry in zip(rows,entries):
        if (row['id'],row['split'])!=(entry['id'],entry['split']):
            raise ValueError('GameIR header IDs/order/splits mismatch')
        for key in ('lr','hr'):
            item=entry['files'][key]
            path=PurePosixPath(row[key])
            if not path.is_absolute(): path=PurePosixPath(raw['data_root'])/path
            if str(path)!=item['path'] or item['size']<=0:
                raise ValueError('GameIR header path/stat mismatch')
        lr,hr=entry['files']['lr'],entry['files']['hr']
        shape=(lr['height'],lr['width'],hr['height'],hr['width'])
        if shape[2:] != (2*shape[0],2*shape[1]):raise ValueError('GameIR header geometry mismatch')
        shapes.add(shape)
    if len(shapes)!=1:raise ValueError('GameIR profile requires uniform full-frame shapes')
    h,w,hh,ww=shapes.pop()
    provenance=read(base/'provenance.json')
    if provenance['manifest_sha256']!=identity or provenance['counts']!=counts:
        raise ValueError('GameIR provenance mismatch')
    return dict(name='GameIR',profile=raw['profile'],manifest=evidence['source_manifest_path'],
        manifest_sha256=identity,source_manifest_path=evidence['source_manifest_path'],
        source_manifest_sha256=identity,data_root=raw['data_root'],counts=counts,scale=2,
        lr_shape=[3,h,w],hr_shape=[3,hh,ww],test_access='metadata_only_forbidden_pixels',
        evidence={name:{'path':'ops/gameir-evidence/'+name,'sha256':sha(base/name)} for name in
            ('DATASET_EVIDENCE.json','TRAIN_VALIDATION_HEADERS.json','provenance.json','dataset_reference.json')})


def validate_gameir_execution_config(config,project_root=None,*,check_runtime_paths=True):
    """Verify source proofs and reachable runtime paths; never decode image pixels.

    check_runtime_paths=False is for explicit historical metadata-only inspection,
    never a formal execution readiness result.
    """
    if config.get('schema')!='gameir.architecture-class-sweep.v1':
        raise ValueError('formal execution requires the new GameIR architecture class schema')
    root=Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    expected=verified_gameir_dataset(root/'ops/gameir-evidence')
    if config.get('dataset')!=expected:
        raise ValueError('formal GameIR dataset name/profile/source/root/counts/shapes/evidence binding differs')
    if config.get('timing',{}).get('input_shape')!=[1]+expected['lr_shape']:
        raise ValueError('timing shape differs from verified GameIR LR metadata')
    if config.get('sweep',{}).get('validation_frames')!=expected['counts']['validation']:
        raise ValueError('validation frame count differs from verified GameIR metadata')
    if check_runtime_paths:
        resolve_dataset_paths(expected, config.get('dataset_relocation'), require_files=True)
    return expected
