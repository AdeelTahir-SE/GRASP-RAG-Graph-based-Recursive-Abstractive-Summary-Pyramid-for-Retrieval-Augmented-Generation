"""Training, in the three stages from the README.

  a  Fine-tune BART on body -> abstract (no prefix).
  b  Train GNN + boundary head on boundary labels (BCE).
  c1 Train the prefix (attention pool + projection) with BART and GNN frozen.
  c2 Fine-tune everything jointly: L = L_summary + lambda * L_boundary.

Each stage loads the previous stage's checkpoint (or the base models) and
saves to <output_dir>/stage_<name>.
"""

from __future__ import annotations

import contextlib
import json
import logging
import random
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch

from .boundary import boundary_loss
from .config import GraspConfig, resolve_device
from .data import (
    collate_boundary,
    collate_summary,
    doc_paragraphs,
    infinite_batches,
    load_arxiv,
    load_markdown_boundary_examples,
    make_summary_examples,
    make_synthetic_boundary_examples,
    boundary_pos_weight,
)
from .model import GraspModel, load_tokenizer

log = logging.getLogger(__name__)
STAGES = ["a", "b", "c1", "c2"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_trainable(params, flag: bool) -> None:
    for p in params:
        p.requires_grad_(flag)


class AmpContext:
    """bf16 where supported, else fp16 with a GradScaler; off on CPU."""

    def __init__(self, device: torch.device, enabled: bool):
        self.enabled = enabled and device.type == "cuda"
        self.dtype = torch.bfloat16 if self.enabled and torch.cuda.is_bf16_supported() else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.enabled and self.dtype == torch.float16)
        self.device_type = device.type

    def autocast(self):
        if not self.enabled:
            return contextlib.nullcontext()
        return torch.autocast(self.device_type, dtype=self.dtype)


def run_loop(
    name: str,
    model: GraspModel,
    param_groups: list[dict],
    loss_fn: Callable[[], tuple[torch.Tensor, dict]],
    steps: int,
    cfg: GraspConfig,
    device: torch.device,
    out_dir: Path,
    tokenizer,
) -> None:
    from transformers import get_linear_schedule_with_warmup

    if steps <= 0:
        log.info("stage %s: 0 steps, skipped", name)
        return
    t = cfg.train
    param_groups = [g for g in param_groups if any(p.requires_grad for p in g["params"])]
    for g in param_groups:
        g["params"] = [p for p in g["params"] if p.requires_grad]
    opt = torch.optim.AdamW(param_groups, weight_decay=t.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(t.warmup_ratio * steps), steps)
    amp = AmpContext(device, t.mixed_precision)
    params = [p for g in param_groups for p in g["params"]]

    model.train()
    history: list[dict] = []
    running: dict[str, float] = {}
    t0 = time.time()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(t.grad_accum):
            with amp.autocast():
                loss, logs = loss_fn()
            amp.scaler.scale(loss / t.grad_accum).backward()
            for k, v in logs.items():
                running[k] = running.get(k, 0.0) + v / t.grad_accum
        amp.scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        amp.scaler.step(opt)
        amp.scaler.update()
        sched.step()

        if step % t.log_every == 0 or step == steps:
            avg = {k: v / (t.log_every if step % t.log_every == 0 else (step % t.log_every)) for k, v in running.items()}
            avg.update(step=step, lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1))
            history.append(avg)
            log.info("stage %s step %d/%d %s", name, step, steps, {k: round(v, 4) if isinstance(v, float) else v for k, v in avg.items()})
            running = {}
        if t.save_every and step % t.save_every == 0 and step != steps:
            model.save(out_dir, tokenizer)

    model.save(out_dir, tokenizer)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    model.eval()


# ---------------------------------------------------------------------------


class Trainer:
    def __init__(self, cfg: GraspConfig, init: str | None = None, encoder=None, tokenizer=None, docs=None, boundary_examples=None):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        set_seed(cfg.train.seed)
        self.out_root = Path(cfg.train.output_dir)
        self.out_root.mkdir(parents=True, exist_ok=True)

        self.model = GraspModel.load(init) if init else GraspModel(cfg)
        if init:
            self.model.cfg = cfg   # use the run's config (lambda, lrs, flags), keep the weights
        self.model.to(self.device)
        if cfg.train.gradient_checkpointing:
            self.model.decoder.bart.gradient_checkpointing_enable()
        self.tokenizer = tokenizer or load_tokenizer(cfg, init)
        if encoder is None:
            from .encoder import SentenceEncoder

            encoder = SentenceEncoder(cfg.encoder.model_name, self.device, cfg.encoder.batch_size)
        self.encoder = encoder

        self._docs = docs
        self._summary = None
        self._boundary = boundary_examples
        self._pos_weight = None

    # -- data (built lazily, once) -------------------------------------
    def docs(self) -> list[dict]:
        if self._docs is None:
            log.info("loading %d training documents from %s", self.cfg.data.train_docs, self.cfg.data.dataset)
            self._docs = load_arxiv(self.cfg, "train", self.cfg.data.train_docs)
        return self._docs

    def summary_examples(self):
        if self._summary is None:
            self._summary = make_summary_examples(self.docs(), self.cfg, self.tokenizer)
            log.info("%d summary examples", len(self._summary))
        return self._summary

    def boundary_examples(self):
        if self._boundary is None:
            d = self.cfg.data
            if d.boundary_source == "markdown":
                self._boundary = load_markdown_boundary_examples(d.boundary_path, self.cfg)
            elif d.boundary_source == "synthetic":
                paras = [doc_paragraphs(doc, self.cfg) for doc in self.docs()]
                self._boundary = make_synthetic_boundary_examples(paras, self.cfg, d.boundary_examples, self.cfg.train.seed)
            else:
                raise ValueError(f"unknown boundary_source {d.boundary_source!r}")
            log.info("%d boundary examples", len(self._boundary))
        if self._pos_weight is None:
            self._pos_weight = boundary_pos_weight(self._boundary)
        return self._boundary

    # -- losses ---------------------------------------------------------
    def _summary_loss(self, it: Iterator, use_prefix: bool):
        batch = collate_summary(next(it), self.tokenizer, self.cfg, self.encoder if use_prefix else None, self.device)
        if use_prefix:
            h = self.model.contextualize(batch["x"], batch["node_mask"])
            out = self.model.decoder(batch["input_ids"], batch["attention_mask"], batch["labels"], h, batch["node_mask"])
        else:
            out = self.model.decoder(batch["input_ids"], batch["attention_mask"], batch["labels"])
        return out.loss

    def _boundary_loss(self, it: Iterator):
        batch = collate_boundary(next(it), self.encoder, self.device)
        h = self.model.contextualize(batch["x"], batch["node_mask"])
        logits = self.model.boundary_logits(h)
        return boundary_loss(logits, batch["labels"], batch["node_mask"], self._pos_weight)

    # -- stages ---------------------------------------------------------
    def _groups(self, bart: bool, heads: bool):
        t = self.cfg.train
        groups = []
        if bart:
            groups.append({"params": list(self.model.bart_parameters()), "lr": t.lr_bart})
        if heads:
            groups.append({"params": list(self.model.head_parameters()), "lr": t.lr_heads})
        return groups

    def stage_a(self):
        set_trainable(self.model.parameters(), False)
        set_trainable(self.model.bart_parameters(), True)
        it = infinite_batches(self.summary_examples(), self.cfg.train.batch_size, self.cfg.train.seed)

        def loss_fn():
            loss = self._summary_loss(it, use_prefix=False)
            return loss, {"l_sum": loss.item()}

        run_loop("a", self.model, self._groups(True, False), loss_fn, self.cfg.train.stage_a_steps, self.cfg, self.device, self.out_root / "stage_a", self.tokenizer)

    def stage_b(self):
        set_trainable(self.model.parameters(), False)
        set_trainable(self.model.gnn.parameters(), True)
        set_trainable(self.model.boundary.parameters(), True)
        it = infinite_batches(self.boundary_examples(), self.cfg.train.boundary_batch_size, self.cfg.train.seed)

        def loss_fn():
            loss = self._boundary_loss(it)
            return loss, {"l_bnd": loss.item()}

        run_loop("b", self.model, self._groups(False, True), loss_fn, self.cfg.train.stage_b_steps, self.cfg, self.device, self.out_root / "stage_b", self.tokenizer)

    def stage_c1(self):
        set_trainable(self.model.parameters(), False)
        set_trainable(self.model.prefix_parameters(), True)
        it = infinite_batches(self.summary_examples(), self.cfg.train.batch_size, self.cfg.train.seed + 1)

        def loss_fn():
            loss = self._summary_loss(it, use_prefix=True)
            return loss, {"l_sum": loss.item()}

        run_loop("c1", self.model, self._groups(False, True), loss_fn, self.cfg.train.stage_c1_steps, self.cfg, self.device, self.out_root / "stage_c1", self.tokenizer)

    def stage_c2(self):
        set_trainable(self.model.parameters(), True)
        s_it = infinite_batches(self.summary_examples(), self.cfg.train.batch_size, self.cfg.train.seed + 2)
        b_it = infinite_batches(self.boundary_examples(), self.cfg.train.boundary_batch_size, self.cfg.train.seed + 2)
        lam = self.cfg.train.lambda_boundary
        use_prefix = self.cfg.decoder.use_prefix

        def loss_fn():
            l_sum = self._summary_loss(s_it, use_prefix=use_prefix)
            l_bnd = self._boundary_loss(b_it)
            return l_sum + lam * l_bnd, {"l_sum": l_sum.item(), "l_bnd": l_bnd.item()}

        run_loop("c2", self.model, self._groups(True, True), loss_fn, self.cfg.train.stage_c2_steps, self.cfg, self.device, self.out_root / "stage_c2", self.tokenizer)

    def run(self, stages: list[str]) -> Path:
        for s in stages:
            if s not in STAGES:
                raise ValueError(f"unknown stage {s!r}; choose from {STAGES}")
            if s == "c1" and not self.cfg.decoder.use_prefix:
                log.info("decoder.use_prefix is false: skipping c1")
                continue
            log.info("=== stage %s ===", s)
            getattr(self, f"stage_{s}")()
        final = self.out_root / "final"
        self.model.save(final, self.tokenizer)
        return final
