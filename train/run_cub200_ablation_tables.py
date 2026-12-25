"""CUB-200 matched head and exemplar-size experiments (Tables 5 and 6)."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch import nn

from Model.RelationKAN import RelationKAN
from Model.kan_model import image_identity
from train.kan_session_data import (
    _by_class_id, _identity, _official_split, _remap_rows, load_session_data,
    session_lineage,
)
from train.relation_kan_features import ResNetFeatureCache
from train.relation_kan_robust_training import evaluate_robust, finetune
from train.retrain_calibrated_relation_kan import state_digest
from train.retrain_kan_sessions import verify_or_write, write_json
from train.retrain_relation_kan_sessions import ExemplarBank
from train.tune_relation_kan import ROOT, ORIGINAL_RUN, CLIP_SOURCE, batches_for


SCRATCH = ROOT / 'artifacts/relation_kan_scratch_calibrated_20261219'
SCRATCH_WEIGHTS = ROOT / 'weights/kan_cub200_relation_scratch_calibrated_20261219'
POLICIES = ('uniform15', 'rank15', 'rank20')


def select_support(data, dataset_root):
    train_dirs = _by_class_id((p for p in (dataset_root / 'train').iterdir() if p.is_dir()), 'train')
    ec_files = _by_class_id((ROOT / 'Ec_result').glob('*_Ec.json'), 'EC files')
    split = _official_split(dataset_root.parent)
    test_hashes = {row['image_sha256'] for rows in data.test_samples_by_class.values() for row in rows}
    supports = {policy: {} for policy in POLICIES}
    for class_id, name in enumerate(data.support_by_class, 1):
        payload = json.loads(ec_files[class_id].read_text(encoding='utf-8-sig'))
        rows, _ = _remap_rows(payload, class_id, train_dirs, dataset_root.parent, split)
        if len(rows) < 20:
            raise ValueError(f'{name} has only {len(rows)} ranked exemplars')
        # Uniform sampling spans the entire ordered bank, including both ends.
        uniform = [rows[round(i * (len(rows) - 1) / 14)] for i in range(15)]
        selections = dict(uniform15=uniform, rank15=rows[:15], rank20=rows[:20])
        for policy, selected in selections.items():
            paths = [row['path'] for row in selected]
            if len(set(paths)) != len(selected):
                raise ValueError(f'Duplicate paths in {policy} for {name}')
            for path in paths:
                if _identity(path, data.identities) in test_hashes:
                    raise ValueError(f'Test image in {policy} support: {path}')
            supports[policy][name] = paths
    return supports


def make_model(head, config):
    model = RelationKAN(**config)
    if head == 'MLP':
        # Matched ordinary MLP with the same initialized linear layers,
        # modality encoders, attention, projection, and relation networks.
        model.kan.sp1 = nn.Identity()
        model.kan.sp2 = nn.Identity()
    return model


def run_one(args, cache, data, supports, options, session, policy, head):
    view = data.view(session)
    source = torch.load(SCRATCH_WEIGHTS / f'relation_kan_s{session:02d}.pth',
                        map_location='cpu', weights_only=True)
    if source['lineage'] != session_lineage(view, data.identities) or source['support'] != view.support:
        raise ValueError('Reference training samples or class order changed')
    if source['backbone_sha256'] != args.backbone_sha256:
        raise ValueError('Reference backbone changed')
    view.support = {name: supports[policy][name] for name in view.seen_classes}
    config = source['model_config']
    directory = args.run_dir / policy / head.lower() / f's{session:02d}'
    checkpoint_path = args.checkpoint_dir / policy / head.lower() / f's{session:02d}.pth'
    train_ids = source['metadata']['train_indices']
    val_ids = source['metadata']['val_indices']
    protocol = dict(session=session, head=head, memory=policy, support=view.support,
                    lineage=session_lineage(view, data.identities),
                    model_config=config, training_config=options,
                    train_indices=train_ids, val_indices=val_ids,
                    backbone_sha256=args.backbone_sha256,
                    clip_k=args.clip_k, candidate_k=args.candidate_k)
    verify_or_write(directory / 'protocol.json', protocol)
    if (directory / 'result.json').exists():
        if not checkpoint_path.is_file():
            raise ValueError(f'Result lacks checkpoint: {checkpoint_path}')
        return json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    print(f'RUN {policy} {head} SESSION {session} | {len(view.seen_classes)} classes | '
          f'{len(view.train_samples)} train/val, {len(view.test_samples)} test', flush=True)
    bank = ExemplarBank(view.support, data.identities, cache, args.device)
    torch.manual_seed(options['seed'])
    model = make_model(head, config).to(args.device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not checkpoint_path.exists():
        train_batches = batches_for(args, cache, data, view, bank, 'train')
        initial_hash = state_digest(model.state_dict())
        state, report = finetune(model, train_batches, train_ids, val_ids, options, device=args.device)
        if report['best_epoch'] <= 0 or state_digest(state) == initial_hash:
            raise RuntimeError('Training did not select learned weights')
        checkpoint = dict(protocol=protocol, model_state=state, report=report,
                          initial_head_sha256=initial_hash, trained_head_sha256=state_digest(state))
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temp = checkpoint_path.with_suffix('.tmp')
        torch.save(checkpoint, temp)
        temp.replace(checkpoint_path)
        write_json(directory / 'training.json', report)
        del train_batches, state, checkpoint
        torch.cuda.empty_cache()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint['protocol'] != protocol:
        raise ValueError('Checkpoint experiment protocol differs')
    model.load_state_dict(checkpoint['model_state'], strict=True)
    test_batches = batches_for(args, cache, data, view, bank, 'test')
    metrics = evaluate_robust(model, test_batches, range(len(view.test_samples)),
                              options['eval_batch_size'], seed=options['evaluation_seed'])
    result = dict(session=session, classes=len(view.seen_classes), memory=policy, head=head,
                  train_queries=len(view.train_samples), test_queries=len(view.test_samples),
                  best_epoch=checkpoint['report']['best_epoch'], parameters=parameter_count,
                  checkpoint=str(checkpoint_path), **metrics)
    write_json(directory / 'result.json', result)
    print(f'COMPLETE {policy} {head} SESSION {session} | acc={metrics["clean"]:.4f}% '
          f'robust={metrics["robust_mean"]:.4f}% recall={metrics["candidate_recall"]:.4f}%', flush=True)
    return result


def write_tables(directory, rows):
    by_key = {(r['memory'], r['head'], r['session']): r for r in rows}
    with (directory / 'table5.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', *[f'S{i} ({100+10*i})' for i in range(11)], 'Avg.'])
        for head in ('KAN', 'MLP'):
            values = [by_key.get(('uniform15', head, s), {}).get('clean') for s in range(11)]
            avg = sum(values) / 11 if all(v is not None for v in values) else None
            writer.writerow([head, *[f'{v:.2f}' if v is not None else '' for v in values],
                             f'{avg:.2f}' if avg is not None else ''])
    with (directory / 'table6.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', 'A0', 'A10', 'PD (percentage points)', 'Source'])
        writer.writerow(['Prototype-only (TOPIC)', '68.68', '26.26', '42.42', 'Published reference'])
        for policy, title in [('rank15', 'Exemplar (size=15)'), ('rank20', 'Exemplar (size=20)'),
                              ('uniform15', 'Exemplar (size=15, uniformly)')]:
            a0 = by_key.get((policy, 'KAN', 0), {}).get('clean')
            a10 = by_key.get((policy, 'KAN', 10), {}).get('clean')
            writer.writerow([title, f'{a0:.2f}' if a0 is not None else '',
                             f'{a10:.2f}' if a10 is not None else '',
                             f'{a0-a10:.2f}' if a0 is not None and a10 is not None else '',
                             'Retrained RelationKAN'])
    write_json(directory / 'summary.json', {'completed_runs': len(rows), 'runs': rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_root', type=Path, required=True)
    parser.add_argument('--run_dir', type=Path, required=True)
    parser.add_argument('--checkpoint_dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.run_dir = args.run_dir.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4)
    previous_config = json.loads((SCRATCH / 'run_config.json').read_text(encoding='utf-8'))
    options = previous_config['scratch_training_config']
    args.clip_source = CLIP_SOURCE
    args.clip_k, args.candidate_k = 50, 100
    args.backbone_sha256 = image_identity(ROOT / 'weights/backbone_full.pth')
    data = load_session_data(args.dataset_root, novel_support_policy='all')
    supports = select_support(data, args.dataset_root)
    verify_or_write(args.run_dir / 'memory_membership.json', supports)
    cache = ResNetFeatureCache(ROOT / 'weights', device=args.device,
                               cache_dir=ORIGINAL_RUN / 'frozen_resnet_features')
    # Finish the endpoint ablations early, then fill the intermediate table cells.
    experiments = [(s, p, h) for s in (0, 10) for p, h in
                   [('uniform15', 'KAN'), ('uniform15', 'MLP'), ('rank15', 'KAN'), ('rank20', 'KAN')]]
    experiments += [(s, 'uniform15', h) for s in range(1, 10) for h in ('KAN', 'MLP')]
    rows = []
    for s, policy, head in experiments:
        rows.append(run_one(args, cache, data, supports, options, s, policy, head))
        write_tables(args.run_dir, rows)
        torch.cuda.empty_cache()
    print('ALL 26 RUNS COMPLETED', flush=True)


if __name__ == '__main__':
    main()
