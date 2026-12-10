#!/usr/bin/env python3
"""Ajuste QLoRA do Qwen3-1.7B nas conversas socráticas em português e inglês (RF09).

Precisa de GPU NVIDIA; com os padrões abaixo o pico é de ~2,7 GB de VRAM (cabe em 6 GB).
Uso (da raiz do repositório, depois do gerar_dialogos.py):
  python3 src/socratic/train.py
O adaptador LoRA vai para data/model/socratic/adapter (fora do git) e
as métricas de validação para data/socratic-train.json (entra no git).
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-1.7B"


def to_prompt_completion(conversations):
    prompts, completions = [], []
    for messages in conversations:
        for i, m in enumerate(messages):
            if m["role"] == "assistant":
                prompts.append(messages[:i])
                completions.append([m])
    return {"prompt": prompts, "completion": completions, "chat_template_kwargs": [{"enable_thinking": False}] * len(prompts)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", nargs="+", default=["data/data/socratic-pt", "data/data/socratic-pt-busca",
                                                 "data/data/socratic-en", "data/data/socratic-en-busca"],
                   help="pastas com train.jsonl e validation.jsonl; as conversas de todas entram juntas")
    p.add_argument("--out", default="data/model/socratic/adapter")
    p.add_argument("--report", default="data/socratic-train.json")
    p.add_argument("--base", default=BASE_MODEL)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=2560)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20261110)
    p.add_argument("--max-examples", type=int, default=0,
                   help="usa so N exemplos de treino (sorteados pela semente); 0 usa todos")
    p.add_argument("--max-eval-examples", type=int, default=200,
                   help="usa so N exemplos de validacao (0 usa todos)")
    p.add_argument("--max-steps", type=int, default=-1,
                   help="para depois de N passos do otimizador (teste de memoria); -1 treina as epocas")
    p.add_argument("--eval-steps", type=int, default=50,
                   help="a cada N passos mede a perda de validacao (a curva vai para o MLflow)")
    p.add_argument("--optim", default="paged_adamw_8bit",
                   help="otimizador; o paged 8-bit poupa VRAM em GPUs de 6 GB")
    p.add_argument("--base-name", default=None,
                   help="nome curto do modelo base nos relatorios (padrao: o proprio --base)")
    args = p.parse_args()

    # Com o MLflow instalado (src/mlflow/setup.sh), o treino vai para o banco da trilha.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlflow"))
    use_mlflow = importlib.util.find_spec("mlflow") is not None
    if use_mlflow:
        from common import setup
        setup("logbook-modelo-socratico")
        import mlflow
        os.environ["MLFLOW_TRACKING_URI"] = mlflow.get_tracking_uri()
        os.environ["MLFLOW_EXPERIMENT_NAME"] = "logbook-modelo-socratico"

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    data = load_dataset("json", data_files={
        "train": [f"{d}/train.jsonl" for d in args.data],
        "validation": [f"{d}/validation.jsonl" for d in args.data]})
    for split_name in ("train", "validation"):
        for col in ("id", "questionId"):
            if col in data[split_name].column_names:
                leaked = [qid for qid in data[split_name][col] if str(qid).startswith("2024-")]
                if leaked:
                    raise SystemExit(f"erro: vazamento de questões de avaliação 2024 em {split_name}: {leaked[:3]}")
    # Um exemplo por pergunta do tutor: o prompt é a conversa até ali e a
    # perda cai só na pergunta (completion), não nas falas do aluno.
    data = data.map(lambda batch: to_prompt_completion(batch["messages"]), batched=True,
                    remove_columns=data["train"].column_names)

    tokenizer = AutoTokenizer.from_pretrained(args.base)

    # Em 6 GB de VRAM so cabem sequencias curtas: fica o exemplo cujo prompt mais a
    # pergunta cabe em --max-len (sem cortar a pergunta, que e o que o modelo aprende),
    # e o corte por quantidade e sorteado pela semente.
    def fits(batch):
        full = [p + c for p, c in zip(batch["prompt"], batch["completion"])]
        ids = tokenizer.apply_chat_template(full, tokenize=True, add_generation_prompt=False,
                                            enable_thinking=False)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        return [len(x) <= args.max_len for x in ids]

    total_before = {k: len(v) for k, v in data.items()}
    data = data.filter(fits, batched=True, batch_size=512)
    kept_after_length = {k: len(v) for k, v in data.items()}
    data["train"] = data["train"].shuffle(seed=args.seed)
    data["validation"] = data["validation"].shuffle(seed=args.seed)
    if args.max_examples:
        data["train"] = data["train"].select(range(min(args.max_examples, len(data["train"]))))
    if args.max_eval_examples:
        data["validation"] = data["validation"].select(
            range(min(args.max_eval_examples, len(data["validation"]))))
    print(f"exemplos: {total_before} -> cabem em {args.max_len} tokens: {kept_after_length} "
          f"-> usados: train={len(data['train'])} validation={len(data['validation'])}", flush=True)

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    config = SFTConfig(
        output_dir=str(Path(args.out).parent / "checkpoints"),
        num_train_epochs=args.epochs, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.03,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, gradient_checkpointing=True,
        max_length=args.max_len, completion_only_loss=True,
        bf16=True, eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.eval_steps * 2, logging_steps=10,
        max_steps=args.max_steps, optim=args.optim, save_total_limit=1,
        # As curvas de perda vão para o MLflow quando ele está instalado.
        seed=args.seed, report_to=["mlflow"] if use_mlflow else [],
        model_init_kwargs={"quantization_config": quant, "dtype": torch.bfloat16},
    )
    trainer = SFTTrainer(model=args.base, args=config, train_dataset=data["train"],
                         eval_dataset=data["validation"], processing_class=tokenizer, peft_config=lora)

    started = time.time()
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)

    report = {"base": args.base, "adapter": args.out, "train_examples": len(data["train"]),
              "validation_examples": len(data["validation"]), "eval_loss": metrics.get("eval_loss"),
              "minutes": round((time.time() - started) / 60, 1),
              "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
              "examples_before_length_filter": total_before["train"],
              "examples_fitting_max_len": kept_after_length["train"],
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "hyperparameters": {k: v for k, v in vars(args).items() if k not in ("data", "out", "report")}}
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if use_mlflow:
        # Resumo do treino, adaptador e modelo pyfunc (src/mlflow/log_run.py).
        from log_run import main as log_run
        mlflow.end_run()  # o callback do Trainer deixa a run das curvas aberta
        log_run(["socratic-train", "--dir", str(Path(args.report).parent), "--artifact", args.out])


if __name__ == "__main__":
    main()
