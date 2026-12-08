"""Supervised fine-tuning de ghost sur des exemples prompt→completion.

Entrée JSONL : {"prompt":"...", "completion":"...", "license":"..."}
La loss ignore les tokens du prompt et n'entraîne que la completion.

Exemple :
  python examples/train_ghost_sft.py instructions.jsonl --base runs/pretrain \
      --output runs/ghost-tools --epochs 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from ghost import data, nn
from ghost.llm import GPTModel
from ghost.text import Tokenizer


def atomic_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def encode_pair(tokenizer, prompt, completion, max_seq_len):
    prompt_ids = tokenizer.encode(prompt.rstrip() + "\n")
    completion_ids = tokenizer.encode(completion)
    if not completion_ids:
        return None
    # Ne coupe pas une sortie JSON au milieu et ne supprime pas le début
    # du prompt système pour faire entrer une réponse trop longue.
    if len(completion_ids) > max_seq_len:
        return None
    if len(prompt_ids) + len(completion_ids) > max_seq_len + 1:
        return None
    if not prompt_ids:
        return None
    return prompt_ids + completion_ids, len(prompt_ids)


def masked_loss(model, tokenizer, example, context):
    pair = encode_pair(tokenizer, example.prompt, example.completion, context)
    if pair is None:
        return None
    sequence, target_start = pair
    logits_all = model.forward(sequence[:-1])
    start_row = target_start - 1
    logits = logits_all.transpose().slice_cols(start_row, len(sequence) - target_start).transpose()
    loss = nn.cross_entropy_loss_ids(logits, sequence[target_start:])
    value = float(loss.data)
    loss.free_graph()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="JSONL prompt/completion")
    parser.add_argument("--base", required=True, help="Répertoire avec tokenizer.json et model.json du pré-entraînement")
    parser.add_argument("--output", default="runs/ghost-sft")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("epochs doit être positif, learning-rate > 0 et weight-decay >= 0")

    base = Path(args.base).expanduser().resolve()
    tokenizer_path = base / "tokenizer.json"
    model_path = base / "model.json"
    if not tokenizer_path.is_file() or not model_path.is_file():
        parser.error("--base doit contenir tokenizer.json et model.json")
    tokenizer = Tokenizer().load(tokenizer_path)
    base_state = json.loads(model_path.read_text(encoding="utf-8"))
    config = base_state.get("config")
    if not isinstance(config, dict):
        parser.error("Le model.json fourni ne contient pas une configuration GPT reconnue.")
    model = GPTModel(
        vocab_size=config["vocab_size"], d_model=config["d_model"],
        n_heads=config["n_heads"], n_layers=config["n_layers"],
        max_seq_len=config["max_seq_len"], ff_mult=config["ff_mult"], seed=args.seed,
    )
    model.load(model_path)

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset_dir = output / "dataset"
    report = data.InstructionDatasetBuilder(seed=args.seed).build(args.manifest, dataset_dir)
    train_examples = list(data.iter_instruction_split(dataset_dir, "train"))
    val_examples = list(data.iter_instruction_split(dataset_dir, "validation"))
    if not train_examples:
        model.free()
        raise SystemExit("Le split train est vide. Ajoutez davantage d'exemples ou changez les fractions.")

    # Vérifie les longueurs avant de lancer les époques : auparavant, les
    # exemples trop longs étaient ignorés silencieusement, même si le run
    # affichait 12 époques terminées avec zéro mise à jour des poids.
    train_pairs = []
    skipped_train = 0
    for example in train_examples:
        pair = encode_pair(tokenizer, example.prompt, example.completion, model.max_seq_len)
        if pair is None:
            skipped_train += 1
        else:
            train_pairs.append((example, pair))
    val_pairs = []
    skipped_validation = 0
    for example in val_examples:
        pair = encode_pair(tokenizer, example.prompt, example.completion, model.max_seq_len)
        if pair is None:
            skipped_validation += 1
        else:
            val_pairs.append((example, pair))
    if len(train_pairs) < 50:
        model.free()
        raise SystemExit(
            f"Trop peu d'exemples SFT entraînables : {len(train_pairs)} ; "
            f"{skipped_train} exemples train dépassent {model.max_seq_len} tokens."
        )
    if not val_pairs:
        model.free()
        raise SystemExit(
            f"Aucun exemple de validation n'entre dans le contexte de {model.max_seq_len} tokens."
        )

    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    base_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    optimizer = nn.AdamW(model.parameters(), lr=args.learning_rate,
                         weight_decay=args.weight_decay)
    rng = random.Random(args.seed)
    start_epoch = 0
    global_step = 0
    checkpoint_path = output / "checkpoint.json"
    if args.resume and checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("format") != "ghost-sft-checkpoint-v1":
            raise SystemExit("Format de checkpoint SFT inconnu.")
        if checkpoint.get("tokenizer_sha256") != tokenizer_hash or checkpoint.get("base_sha256") != base_hash:
            raise SystemExit("Tokenizer ou modèle de base modifié : reprise refusée.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.setstate((3, tuple(checkpoint["rng_state"]), None))
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint["global_step"])

    try:
        print(
            f"Exemples: {report.kept_examples}; train={len(train_examples)} "
            f"({len(train_pairs)} entraînables, {skipped_train} ignorés); "
            f"validation={len(val_examples)} ({len(val_pairs)} entraînables, "
            f"{skipped_validation} ignorés)"
        )
        epoch_metrics = []
        for epoch in range(start_epoch, args.epochs):
            started = time.monotonic()
            shuffled = list(train_pairs)
            rng.shuffle(shuffled)
            losses = []
            for _example, pair in shuffled:
                sequence, target_start = pair
                losses.append(model.train_step(sequence, optimizer, target_start=target_start))
                global_step += 1
            val_losses = [
                value for example, _pair in val_pairs
                if (value := masked_loss(model, tokenizer, example, model.max_seq_len)) is not None
            ]
            if not losses:
                raise SystemExit("Aucune mise à jour SFT effectuée : entraînement interrompu.")
            train_loss = sum(losses) / len(losses)
            val_loss = sum(val_losses) / len(val_losses) if val_losses else None
            epoch_metrics.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "optimizer_steps": len(losses),
                "elapsed_seconds": round(time.monotonic() - started, 2),
            })
            print(f"epoch {epoch+1}/{args.epochs} train_loss={train_loss} val_loss={val_loss} steps={len(losses)} elapsed={time.monotonic()-started:.1f}s")
            model.save(str(output / "tool-model.json"))
            atomic_json(checkpoint_path, {
                "format": "ghost-sft-checkpoint-v1", "epoch": epoch + 1,
                "global_step": global_step, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "rng_state": list(rng.getstate()[1]),
                "tokenizer_sha256": tokenizer_hash, "base_sha256": base_hash,
                "dataset_report": report.__dict__,
            })
        if global_step <= 0:
            raise SystemExit("Échec SFT : global_step doit être strictement positif.")
        atomic_json(output / "sft_metrics.json", {
            "format": "ghost-sft-training-metrics-v1",
            "input_examples": report.kept_examples,
            "train_examples": len(train_examples),
            "trainable_train_examples": len(train_pairs),
            "skipped_train_examples": skipped_train,
            "validation_examples": len(val_examples),
            "trainable_validation_examples": len(val_pairs),
            "skipped_validation_examples": skipped_validation,
            "epochs_completed": len(epoch_metrics),
            "global_step": global_step,
            "epoch_metrics": epoch_metrics,
        })
        print(f"Modèle SFT sauvegardé : {output / 'tool-model.json'}")
    finally:
        optimizer.free()
        model.free()


if __name__ == "__main__":
    main()
