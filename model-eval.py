
import os
import sys
import torch
import argparse
import evaluate
import warnings
import numpy as np
import torch.distributed as dist

from datasets import load_from_disk
from vllm import LLM, SamplingParams
from bert_score import score as bert_score
from transformers import set_seed, logging

from utils.utils import postprocess_output

warnings.filterwarnings("ignore")
logging.set_verbosity_error()
set_seed(42)

# ---------------------------
# Arguments
# ---------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--max_tokens", type=int, default=1024)          # safer default
parser.add_argument("--max_model_len", type=int, default=2048)       # cap prompt+generated tokens
parser.add_argument("--batch_size", type=int, default=64)            # batched generation
parser.add_argument("--dataset", required=True, choices=["val", "test"])
parser.add_argument("--category", required=True,
                    choices=["Movies_and_TV", "CDs_and_Vinyl", "Books"])
parser.add_argument("--eval", required=True, choices=["eval", "infer"])
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--his_len", type=int, default=8)
parser.add_argument("--gpu", default="0")                            # e.g., "0,1,2,3"
parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
parser.add_argument("--tp", type=int, default=1)                     # tensor-parallel size; start at 1
parser.add_argument("--gpu_util", type=float, default=0.80)
parser.add_argument("--bert_model", default="roberta-large")         # lighter than LED for BERTScore

args = parser.parse_args()
category = args.category


# ---------------------------
# Helpers
# ---------------------------
def bf16_supported():
    """bf16 generally requires Ampere (SM80+) and proper PyTorch/CUDA build."""
    try:
        return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    except Exception:
        return False


def to_float(x):
    """Robustly cast metric values to Python float."""
    try:
        return float(x.item()) if hasattr(x, "item") else float(x)
    except Exception:
        return x

        
# ---------------------------
# Multiprocessing & Environment
# ---------------------------
if __name__ == "__main__":
    # Use spawn before touching CUDA/vLLM.
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    # GPU visibility
    gpu_list = [g.strip() for g in args.gpu.split(",") if g.strip()]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_list)

    # Do NOT auto-set TP to len(gpu_list); keep explicit control.
    tp_size = max(1, args.tp)

    # Conservative env for stability
    os.environ.setdefault("HF_HOME", "/home/ec2-user/SageMaker/hf")
    os.environ.pop("TRANSFORMERS_CACHE", None)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")

    # dtype guard
    dtype = args.dtype
    if dtype == "bfloat16" and not bf16_supported():
        print("WARNING: bf16 not supported on this GPU/build. Falling back to float16.", file=sys.stderr)
        dtype = "float16"

    dataset_split = args.dataset

    if args.eval == "infer":
        model_name = "SnowCharmQ/DEP-model"

        sampling_params = SamplingParams(
            max_tokens=args.max_tokens,
            skip_special_tokens=True,
            temperature=args.temperature,
            top_p=0.95,
        )

        # Build LLM with conservative memory settings
        llm = LLM(
            model=model_name,
            dtype=dtype,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=args.gpu_util,
            enforce_eager=True,                 # stability > perf
            max_model_len=args.max_model_len,   # cap prompt+generated length
            max_num_batched_tokens=min(args.max_model_len, 2048),
            trust_remote_code=True,
        )

        # Load the requested split
        ds_path = f"data/dataset_{dataset_split}_{category}"
        personal_dataset = load_from_disk(ds_path)
        prompts = personal_dataset["inp_str"]
        his_diff_embs = [torch.tensor(h) for h in personal_dataset["his_diff_emb"]]

        # Batched generation; write incrementally
        os.makedirs("output", exist_ok=True)
        predictions_path = f"output/predictions_{category}.txt"
        with open(predictions_path, "w", encoding="utf-8") as f:
            for i in range(0, len(prompts), args.batch_size):
                p_batch = prompts[i:i + args.batch_size]
                h_batch = his_diff_embs[i:i + args.batch_size]
                preds = llm.generate(
                    p_batch,
                    his_diff_embs=h_batch,
                    sampling_params=sampling_params,
                )
                for pred in preds:
                    text = pred.outputs[0].text.strip()
                    f.write(text + "\n---------------------------------\n")
                f.flush()  # ensure progress survives a later failure
        print(f"✔ Wrote predictions to {predictions_path}")

    elif args.eval == "eval":
        # Load the requested split
        ds_path = f"data/dataset_{dataset_split}_{category}"
        personal_dataset = load_from_disk(ds_path)
        references = list(personal_dataset["out_str"])

        predictions_path = f"output/predictions_{category}.txt"
        if not os.path.isfile(predictions_path):
            raise FileNotFoundError(
                f"{predictions_path} not found. Run infer first:\n"
                f"  python -u model-eval.py --category {category} --eval infer --dataset {dataset_split} --gpu {args.gpu}"
            )

        with open(predictions_path, "r", encoding="utf-8") as f:
            predictions = f.read().split("\n---------------------------------\n")
        if predictions and predictions[-1] == "":
            predictions = predictions[:-1]

        predictions = [postprocess_output(p) for p in predictions]

        # Metrics
        bleu_metric = evaluate.load("sacrebleu")
        rouge_metric = evaluate.load("rouge")
        meteor_metric = evaluate.load("meteor")

        # HuggingFace sacrebleu expects list of list-of-refs
        refs_for_bleu = [[r] for r in references]

        result_bleu = bleu_metric.compute(predictions=predictions, references=refs_for_bleu)
        result_rouge = rouge_metric.compute(predictions=predictions, references=references)
        result_meteor = meteor_metric.compute(predictions=predictions, references=references)

        P, R, F1 = bert_score(
            predictions,
            references,
            model_type=args.bert_model,  # default "roberta-large" (lighter & widely supported)
            lang="en",
            verbose=False,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        result = {
            "rouge-1": to_float(result_rouge["rouge1"]),
            "rouge-L": to_float(result_rouge["rougeL"]),
            "meteor": to_float(result_meteor["meteor"]),
            "bleu": to_float(result_bleu["score"]),
            "bertscore": float(F1.mean().item()),
        }
        print(result)

# Cleanup
if dist.is_initialized():
    dist.destroy_process_group()
sys.exit(0)
