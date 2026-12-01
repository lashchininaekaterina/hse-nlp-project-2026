"""Self-contained cells used by the BERTweet Colab notebook."""
import gc
import hashlib
import json
import os
import random
import re
import importlib.metadata
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup

HUB_MODEL = 'vinai/bertweet-base'
HUB_REVISION = 'b349c1243407b0dcffeabb2337497477286e27ab'


def setup(training_frame, development_frame, testing_frame, results_dir,
          seeds=(13, 42, 2026), epochs=3, allow_cpu=False, show_progress=True,
          local_model=None, local_tokenizer=None, require_official_sizes=True):
    """Configure this module only; the caller's DistilBERT variables stay intact.

    local_model/local_tokenizer/allow_cpu are for technical checks.
    Normal Colab usage requires only the three dataframes and results_dir.
    """
    global train_df, dev_df, test_df, RESULTS_DIR, SEEDS, EPOCHS, DEVICE
    global BATCH_SIZE, EVAL_BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY
    global WARMUP_RATIO, MAX_GRAD_NORM, MAX_LENGTH, SOFT_COLUMNS, SHOW_PROGRESS
    global MODEL_NAME, MODEL_REVISION, tokenizer, padding
    from packaging.version import Version
    from huggingface_hub import snapshot_download
    if Version(torch.__version__.split('+')[0]) < Version('2.6'):
        raise RuntimeError('BERTweet weights require PyTorch >= 2.6. Use a current Colab GPU runtime.')
    if importlib.metadata.version('emoji') != '0.6.0':
        raise RuntimeError('Install emoji==0.6.0 before setup, then reload this module if needed.')
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    if DEVICE != 'cuda' and not allow_cpu:
        raise RuntimeError('Enable a GPU in Colab before the full BERTweet experiment.')
    SEEDS, EPOCHS = list(seeds), epochs
    BATCH_SIZE, EVAL_BATCH_SIZE = 16, 32
    LEARNING_RATE, WEIGHT_DECAY = 2e-5, 0.01
    WARMUP_RATIO, MAX_GRAD_NORM, MAX_LENGTH = 0.1, 1.0, 128
    SOFT_COLUMNS = ['soft_label_0', 'soft_label_1']
    SHOW_PROGRESS = show_progress
    if not SEEDS or len(SEEDS) != len(set(SEEDS)) or EPOCHS < 1:
        raise ValueError('Use distinct seeds and a positive number of epochs.')
    frames = {'train': training_frame.copy(), 'dev': development_frame.copy(),
              'test': testing_frame.copy()}
    expected = {'train': 6592, 'dev': 1104, 'test': 3057}
    columns = ['record_id', 'text', 'hard_label', *SOFT_COLUMNS, 'domain', 'split']
    fingerprints = {}
    for split, frame in frames.items():
        if require_official_sizes and len(frame) != expected[split]:
            raise ValueError(f'Unexpected {split} size: {len(frame)}')
        if frame[columns].isna().any().any() or not frame['split'].eq(split).all():
            raise ValueError(f'Check {split} labels and columns')
        if not np.allclose(frame[SOFT_COLUMNS].sum(axis=1), 1):
            raise ValueError(f'Invalid soft labels in {split}')
        fingerprints[split] = hashlib.sha256(frame[columns].to_csv(index=False).encode()).hexdigest()
    train_df, dev_df, test_df = frames['train'], frames['dev'], frames['test']
    RESULTS_DIR = str(Path(results_dir))
    root = Path(RESULTS_DIR)
    root.mkdir(parents=True, exist_ok=True)
    config = {'model': HUB_MODEL, 'revision': HUB_REVISION, 'seeds': SEEDS, 'epochs': EPOCHS,
              'batch_size': BATCH_SIZE, 'eval_batch_size': EVAL_BATCH_SIZE,
              'learning_rate': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY,
              'warmup_ratio': WARMUP_RATIO, 'max_grad_norm': MAX_GRAD_NORM,
              'max_length': MAX_LENGTH, 'selection_metric': 'dev_soft_ce',
              'normalization': 'BertweetTokenizer(normalization=True), emoji==0.6.0; <user> -> @USER; <url> -> HTTPURL',
              'data_sha256': fingerprints,
              'technical_check_model': str(local_model) if local_model else None}
    config_file = root / 'settings.json'
    if config_file.exists():
        if json.loads(config_file.read_text()) != config:
            raise RuntimeError('This folder contains a different configuration. Choose a new results_dir.')
    else:
        if any(root.iterdir()):
            raise RuntimeError('Use an empty results_dir for the first launch.')
        save_json(config_file, config)
    save_json(root / 'environment.json', {'python': platform.python_version(), 'device': DEVICE,
        'gpu': torch.cuda.get_device_name(0) if DEVICE == 'cuda' else None,
        'packages': {p: importlib.metadata.version(p) for p in
                     ['torch', 'transformers', 'pandas', 'numpy', 'scikit-learn', 'emoji']}})
    if local_model is None:
        # Download once. All six model initializations then use local files.
        MODEL_NAME = snapshot_download(HUB_MODEL, revision=HUB_REVISION,
            allow_patterns=['config.json', 'pytorch_model.bin', 'vocab.txt', 'bpe.codes'])
    else:
        MODEL_NAME = str(local_model)
    MODEL_REVISION = HUB_REVISION
    tokenizer = AutoTokenizer.from_pretrained(local_tokenizer or MODEL_NAME,
        local_files_only=True, use_fast=False, normalization=True)
    tokenizer.save_pretrained(root / 'tokenizer')
    padding = DataCollatorWithPadding(tokenizer, return_tensors='pt')
    print('Device:', DEVICE)
    print('Results directory:', RESULTS_DIR)
    print('Planned training runs:', 2 * len(SEEDS))
    print('Completed runs will be skipped; an interrupted run restarts from its beginning.')
    return config


def prepare_tweet(text):
    text = re.sub(r'<user>', '@USER', text, flags=re.IGNORECASE)
    return re.sub(r'<url>', 'HTTPURL', text, flags=re.IGNORECASE)


class TweetDataset(Dataset):
    def __init__(self, frame):
        texts = [prepare_tweet(text) for text in frame['text']]
        self.tokens = tokenizer(texts, truncation=True, max_length=MAX_LENGTH)
        self.hard = frame['hard_label'].to_numpy(dtype=np.int64)
        self.soft = frame[SOFT_COLUMNS].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.hard)

    def __getitem__(self, index):
        inputs = {key: values[index] for key, values in self.tokens.items()}
        return inputs, self.hard[index], self.soft[index]


def collate_batch(samples):
    inputs = padding([sample[0] for sample in samples])
    hard = torch.tensor([sample[1] for sample in samples], dtype=torch.long)
    soft = torch.from_numpy(np.stack([sample[2] for sample in samples]))
    return inputs, hard, soft


def make_loader(frame, batch_size, shuffle=False, seed=0):
    return DataLoader(TweetDataset(frame), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate_batch, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def compute_loss(logits, hard_labels, soft_labels, strategy):
    if strategy == 'hard':
        return F.cross_entropy(logits, hard_labels)
    if strategy == 'soft':
        return F.cross_entropy(logits, soft_labels)
    raise ValueError('strategy must be hard or soft')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def predict_log_probs(model, loader):
    model.eval()
    result = []
    for inputs, _, _ in tqdm(loader, desc='Predict', disable=not SHOW_PROGRESS):
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        logits = model(**inputs).logits
        log_p = F.log_softmax(logits.double(), dim=-1)
        result.append(log_p.cpu().numpy())
    return np.concatenate(result)


def evaluate(frame, log_p):
    q = frame[SOFT_COLUMNS].to_numpy(dtype=float)
    y = frame['hard_label'].to_numpy(dtype=int)
    return {
        'macro_f1': float(f1_score(y, log_p.argmax(axis=1), labels=[0, 1],
                                   average='macro', zero_division=0)),
        'soft_ce': float(-(q * log_p).sum(axis=1).mean()),
    }


def prediction_table(frame, log_p):
    result = frame[['record_id', 'split', 'domain', 'hard_label', *SOFT_COLUMNS]].copy()
    result[['p_0', 'p_1']] = np.exp(log_p)
    result[['log_p_0', 'log_p_1']] = log_p
    result['predicted_label'] = log_p.argmax(axis=1)
    return result


def train_model(training_frame, strategy, seed):
    run_dir = Path(RESULTS_DIR) / f'full_seed{seed}_{strategy}'
    completed_file = run_dir / 'completed.json'
    if completed_file.exists():
        record = json.loads(completed_file.read_text())
        if not (run_dir / 'model' / 'model.safetensors').exists():
            raise FileNotFoundError(f'Completed run has no saved weights: {run_dir}')
        print(f'SKIP completed run: seed={seed}, strategy={strategy}')
        record['run_dir'] = str(run_dir)
        return record

    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / 'history.csv').exists():
        print('Restarting this incomplete run from the pretrained model:', run_dir.name)
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, num_labels=2,
        attn_implementation='eager', trust_remote_code=False, local_files_only=True)
    initial_hash = state_hash(model)
    model.to(DEVICE)
    set_seed(seed)
    train_loader = make_loader(training_frame, BATCH_SIZE, shuffle=True, seed=seed)
    dev_loader = make_loader(dev_df, EVAL_BATCH_SIZE)
    no_decay = ('bias', 'LayerNorm.weight', 'layer_norm.weight')
    optimizer = torch.optim.AdamW([
        {'params': [p for n, p in model.named_parameters() if not any(s in n for s in no_decay)],
         'weight_decay': WEIGHT_DECAY},
        {'params': [p for n, p in model.named_parameters() if any(s in n for s in no_decay)],
         'weight_decay': 0.0},
    ], lr=LEARNING_RATE)
    total_steps = EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(WARMUP_RATIO * total_steps),
        num_training_steps=total_steps)

    best_ce, best_epoch = float('inf'), 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, n = 0.0, 0
        for inputs, hard, soft in tqdm(train_loader,
                desc=f'BERTweet/{seed}/{strategy}, epoch {epoch}', disable=not SHOW_PROGRESS):
            inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
            hard, soft = hard.to(DEVICE), soft.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            loss = compute_loss(logits, hard, soft, strategy)
            if not torch.isfinite(loss):
                raise ValueError('Loss is not finite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(hard)
            n += len(hard)

        metrics = evaluate(dev_df, predict_log_probs(model, dev_loader))
        history.append({'epoch': epoch, 'train_loss': total_loss / n,
                        'dev_macro_f1': metrics['macro_f1'], 'dev_soft_ce': metrics['soft_ce']})
        if metrics['soft_ce'] < best_ce:
            best_ce, best_epoch = metrics['soft_ce'], epoch
            model.save_pretrained(run_dir / 'model', safe_serialization=True)
        pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
        print(f'Dev: macro F1={metrics["macro_f1"]:.4f}, soft CE={metrics["soft_ce"]:.4f}')

    record = {'model': 'BERTweet', 'variant': 'full', 'seed': seed, 'strategy': strategy,
              'n_train': len(training_frame), 'best_epoch': best_epoch,
              'best_dev_soft_ce': best_ce, 'initial_state_sha256': initial_hash,
              'run_dir': str(run_dir)}
    save_json(completed_file, record)
    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def train_all():
    """Train missing runs only; preserve every completed run on disk."""
    runs = []
    for seed in SEEDS:
        for strategy in ['hard', 'soft']:
            runs.append(train_model(train_df, strategy, seed))
            pd.DataFrame(runs).to_csv(Path(RESULTS_DIR) / 'runs.csv', index=False)
    load_completed_runs()  # Also verifies matched initialization within seed.
    print('All training runs are complete.')
    return pd.DataFrame(runs)


def load_completed_runs():
    runs = []
    for seed in SEEDS:
        pair = []
        for strategy in ['hard', 'soft']:
            path = Path(RESULTS_DIR) / f'full_seed{seed}_{strategy}' / 'completed.json'
            if not path.exists():
                raise RuntimeError(f'Training is incomplete: seed={seed}, strategy={strategy}')
            record = json.loads(path.read_text())
            record['run_dir'] = str(path.parent)  # Works after moving the result folder.
            runs.append(record)
            pair.append(record)
        if pair[0]['initial_state_sha256'] != pair[1]['initial_state_sha256']:
            raise RuntimeError(f'Initial weights differ within seed {seed}')
    return runs


def evaluate_saved_models():
    runs = load_completed_runs()
    test_loader = make_loader(test_df, EVAL_BATCH_SIZE)
    rows = []
    for run in runs:
        print(f'Test evaluation: seed={run["seed"]}, strategy={run["strategy"]}')
        model = AutoModelForSequenceClassification.from_pretrained(
            Path(run['run_dir']) / 'model', local_files_only=True,
            attn_implementation='eager').to(DEVICE)
        log_p = predict_log_probs(model, test_loader)
        prediction_table(test_df, log_p).to_csv(
            Path(run['run_dir']) / 'test_predictions.csv', index=False)
        meta = {key: run[key] for key in ['model', 'variant', 'seed', 'strategy',
                                         'n_train', 'best_epoch']}
        rows.append({**meta, **evaluate(test_df, log_p)})
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    scores = pd.DataFrame(rows)
    summary = scores.groupby(['model', 'strategy']).agg(
        macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std'),
        soft_ce_mean=('soft_ce', 'mean'), soft_ce_std=('soft_ce', 'std')).reset_index()
    differences = []
    for metric in ['macro_f1', 'soft_ce']:
        pairs = scores.pivot(index='seed', columns='strategy', values=metric)
        delta = pairs['soft'] - pairs['hard']
        differences.append({'model': 'BERTweet', 'metric': metric,
                            'delta_soft_minus_hard_mean': delta.mean(),
                            'delta_std': delta.std(), 'n_seed_pairs': len(delta)})
    paired = pd.DataFrame(differences)
    scores.to_csv(Path(RESULTS_DIR) / 'test_scores.csv', index=False)
    summary.to_csv(Path(RESULTS_DIR) / 'test_summary.csv', index=False)
    paired.to_csv(Path(RESULTS_DIR) / 'paired_differences.csv', index=False)
    return scores, summary, paired


def compare_results(distilbert_scores, bertweet_scores):
    """Compare per-model summaries; this does not select another checkpoint."""
    a = distilbert_scores.copy()
    a['model'] = 'DistilBERT'
    b = bertweet_scores.copy()
    b['model'] = 'BERTweet'
    table = pd.concat([a, b], ignore_index=True).groupby(['model', 'strategy']).agg(
        macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std'),
        soft_ce_mean=('soft_ce', 'mean'), soft_ce_std=('soft_ce', 'std')).reset_index()
    table.to_csv(Path(RESULTS_DIR) / 'model_comparison.csv', index=False)
    return table
