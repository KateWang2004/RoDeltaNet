"""Training schedule, distributed checks, atomic writes, and validation."""

import os, json, math, statistics, time, hashlib, pickle
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def append_json(path, value):
    with Path(path).open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def lr_multiplier(step, total=30000, warmup=1024, minimum=0.1):
    """TorchTitan 0b44d4c LambdaLR, including its one virtual stable step.

    ``step`` is the zero-based optimizer update that is about to execute.
    This deliberately does not decay to exactly minimum on update 30000:
    the pinned author's virtual stable step gives that same endpoint.
    """
    if not 0 <= step < total or not 0 < warmup < total:
        raise ValueError("Invalid absolute schedule step or warmup")
    if step < warmup:
        return (step + 1) / warmup
    if step < warmup + 1:
        return 1.0
    progress = (step + 1 - (warmup + 1)) / (total - warmup)
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


class StopController:
    """Persisted anomaly detection, never a relative-method elimination rule."""

    def __init__(self, state=None):
        state = state or {}
        self.history = list(state.get("history", []))
        self.spike_count = int(state.get("spike_count", 0))
        self.best_nll = state.get("best_nll")
        self.best_step = state.get("best_step")
        self.bad_evaluations = int(state.get("bad_evaluations", 0))

    def observe_loss(self, loss):
        if not math.isfinite(loss):
            return "nonfinite_loss"
        spike = len(self.history) >= 32 and loss > statistics.median(self.history[-32:]) + 2.0
        self.spike_count = self.spike_count + 1 if spike else 0
        self.history = (self.history + [float(loss)])[-32:]
        return "loss_spike_pause" if self.spike_count >= 3 else None

    def observe_validation(self, step, nll):
        if not math.isfinite(nll):
            return False, "nonfinite_validation"
        improved = self.best_nll is None or nll < self.best_nll
        if improved:
            self.best_nll, self.best_step = float(nll), int(step)
        bad = step > 1024 and nll > self.best_nll + 0.15
        self.bad_evaluations = self.bad_evaluations + 1 if bad else 0
        return improved, "validation_deterioration_pause" if self.bad_evaluations >= 3 else None

    def state_dict(self):
        return dict(
            history=self.history,
            spike_count=self.spike_count,
            best_nll=self.best_nll,
            best_step=self.best_step,
            bad_evaluations=self.bad_evaluations,
        )


def atomic_checkpoint(path, value):
    import torch

    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def barrier():
    import torch.distributed as dist

    if dist.is_initialized():
        dist.barrier()


def gather_objects(value, device):
    """HCCL-safe object gather using explicit NPU byte tensors, not CPU collectives."""
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        return [value]
    payload = pickle.dumps(value, protocol=4)
    length = torch.tensor([len(payload)], dtype=torch.int64, device=device)
    lengths = [torch.empty_like(length) for _ in range(dist.get_world_size())]
    dist.all_gather(lengths, length)
    sizes = [int(v.cpu().item()) for v in lengths]
    maximum = max(sizes)
    data = torch.zeros(maximum, dtype=torch.uint8, device=device)
    data[: len(payload)] = torch.tensor(list(payload), dtype=torch.uint8, device=device)
    received = [torch.empty_like(data) for _ in sizes]
    dist.all_gather(received, data)
    return [pickle.loads(bytes(t[:n].cpu().tolist())) for t, n in zip(received, sizes)]


def any_rank(value, device):
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        return bool(value)
    flag = torch.tensor(int(bool(value)), dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.cpu().item())


def model_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        raw = tensor.detach().cpu().contiguous().numpy().tobytes()
        digest.update(name.encode())
        digest.update(raw)
    return digest.hexdigest()


def assert_rank_identity(value, device, label):
    values = gather_objects(value, device)
    if any(item != values[0] for item in values):
        raise RuntimeError("Rank mismatch: " + label)
    return values[0]


def finite_tensors(tensors):
    import torch

    buckets = {}
    for tensor in tensors:
        if torch.is_tensor(tensor):
            buckets.setdefault(tensor.device, []).append(torch.isfinite(tensor).all())
    return all(bool(torch.stack(flags).all().cpu().item()) for flags in buckets.values())


def cpu_tree(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def evaluate(model, dataset, manifest, device, rank, world, expected_targets, deadline_epoch=None):
    """Exactly once per evaluation window; FP64 CPU NLL accumulation by document."""
    import numpy as np
    import torch
    from .device import rng_state, restore_rng
    from .losses import cross_entropy

    saved_rng = rng_state(device)
    previous_training = model.training
    documents = {}
    try:
        model.eval()
        with torch.no_grad():
            for index in range(rank, dataset.num_windows, world):
                if deadline_epoch is not None and time.time() >= deadline_epoch:
                    raise TimeoutError("Original cumulative budget expired during evaluation")
                ids_array, valid = dataset.get_window(index)
                if not 0 < valid <= len(ids_array) - 1:
                    raise ValueError("Invalid evaluation target mask")
                ids = torch.tensor(np.asarray(ids_array, dtype=np.int64)[None], device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    logits, _ = model(ids)
                    losses = cross_entropy(
                        logits[:, :valid], ids[:, 1 : 1 + valid], reduction="none"
                    )
                values = losses.detach().cpu().double().numpy().reshape(-1)
                if not np.isfinite(values).all():
                    raise FloatingPointError("Nonfinite evaluation loss")
                doc_ids = np.asarray(dataset.get_target_documents(index))[:valid]
                source_ids = np.asarray(dataset.get_target_sources(index))[:valid]
                for document in np.unique(doc_ids):
                    mask = doc_ids == document
                    source_values = np.unique(source_ids[mask])
                    if len(source_values) != 1:
                        raise ValueError("A document has inconsistent source identity")
                    entry = documents.setdefault(int(document), [0.0, 0, int(source_values[0])])
                    if entry[2] != int(source_values[0]):
                        raise ValueError("Document source differs between evaluation windows")
                    entry[0] += float(values[mask].sum(dtype=np.float64))
                    entry[1] += int(mask.sum())
                del ids, logits, losses
        all_documents = gather_objects(documents, device)
        merged = {}
        for part in all_documents:
            for document, (nll_sum, count, source) in part.items():
                entry = merged.setdefault(document, [0.0, 0, source])
                if source != entry[2]:
                    raise ValueError("Document source differs between ranks")
                entry[0] += nll_sum
                entry[1] += count
        sources = {}
        for nll_sum, count, source in merged.values():
            entry = sources.setdefault(str(source), [0.0, 0])
            entry[0] += nll_sum
            entry[1] += count
        total = sum(v[0] for v in sources.values())
        count = sum(v[1] for v in sources.values())
        if count != expected_targets:
            raise ValueError(
                "Evaluation target budget mismatch: %d != %d" % (count, expected_targets)
            )

        def metric(nll_sum, targets):
            nll = nll_sum / targets
            return dict(
                nll_sum=nll_sum, targets=targets, nll=nll, ppl=math.exp(nll) if nll < 709 else None
            )

        result = metric(total, count)
        result["sources"] = {
            manifest.get("sources", {}).get(key, key): metric(*values)
            for key, values in sources.items()
        }
        result["documents"] = {str(k): v for k, v in merged.items()}
        result["document_columns"] = ["nll_sum", "targets", "source_id"]
        result["context_length"] = 2048
        return result
    finally:
        model.train(previous_training)
        restore_rng(saved_rng, device)
