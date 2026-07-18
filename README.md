# Reproduction of A-MEM: Agentic Memory for LLM Agents

This repository contains the reproduction of the experiments presented in the paper:

> **A-MEM: Agentic Memory for LLM Agents**  
> Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, Yongfeng Zhang  
> NeurIPS 2025  
> 📄 [Paper](https://arxiv.org/pdf/2502.12110) | 💻 [Official Repository](https://github.com/WujiangXu/AgenticMemory)

This reproduction was conducted as part of a graduate-level research project at Universidade Federal de Campina Grande (UFCG), evaluating whether the tendency of superiority of A-MEM over baselines holds when open-source smaller-scale models are used as the language base.

---

## Environment Setup

### Prerequisites

- Python 3.9
- [Ollama](https://ollama.com) installed and running
- Conda (recommended)

### Installation

```bash
git clone https://github.com/lucasemmanuelsa/artifacts-reproduce-a-mem.git
cd artifacts-reproduce-a-mem

conda create -n myenv python=3.9
conda init
conda activate myenv

pip install -r requirements.txt
```

Download required NLTK data:

```bash
python -c "import nltk; nltk.download('punkt_tab')"
```

---

## ⚠️ AMD GPU Users (ROCm on Windows)

If you are using an AMD GPU on Windows with ROCm, the Ollama default behavior may fall back to CPU, significantly increasing execution time (approximately 10x slower). Before running any experiment, set the following environment variables in PowerShell:

```powershell
$env:OLLAMA_DEBUG = "1"
$env:HIP_VISIBLE_DEVICES = "0"
```

To verify that the GPU is being used correctly, run a quick test while monitoring with `ollama ps`:

```powershell
ollama run qwen2.5:1.5b "responda apenas: ok"
ollama ps
```

The output should show `100% GPU` next to the model name. If it shows `100% CPU`, the environment variables were not applied correctly — close all Ollama processes and retry.

---

## Pull the Models

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
ollama pull llama3.2:1b
ollama pull llama3.2:3b
```

---

## Running the Experiments

### Sanity Check (10% of dataset)

Before running the full experiment, validate the pipeline with a quick test:

```powershell
python test_advanced_robust.py --backend ollama --model qwen2.5:1.5b --dataset data/locomo10.json --ratio 0.1 --output sanidade_1.5b.json
```

You can monitor the memory cache being built:

```powershell
Get-ChildItem "C:\Users\LUCAS\Desktop\amem\A-mem\cached_memories_robust_ollama_qwen2.5_1.5b" | Measure-Object
ollama ps
```

### Full Experiment (single run)

```powershell
python test_advanced_robust.py --backend ollama --model qwen2.5:1.5b --dataset data/locomo10.json --output results_qwen1.5b_run1.json
```

### Multiple Runs (5 executions per model)

To reproduce the statistical analysis (mean ± standard deviation over five executions), run the experiment multiple times and save each output with a distinct name. The script below automates this:

```powershell
$runs = @(1, 2, 3, 4, 5)

foreach ($run in $runs) {
    python test_advanced_robust.py `
        --backend ollama `
        --model qwen2.5:1.5b `
        --dataset data/locomo10.json `
        --output "qwen2.5_1.5b_run$run.json"
}
```

Repeat the same pattern for each model, adjusting `--model` and output filenames accordingly.

> **Note:** After the first execution, memories are cached locally. Subsequent runs reuse the cached memories, so only the QA evaluation step is re-executed. This captures stochastic variability in the response generation phase.

---

## Hyperparameter Analysis (k-sweep)

To analyze the impact of the retrieval parameter `k`, run the experiment with different values. The script below covers `k ∈ {30, 40, 50}` (assuming k=10 and k=20 were already run as the default and a prior step):

```powershell
$kvalues = @(30, 40, 50)

foreach ($k in $kvalues) {
    python test_advanced_robust.py `
        --backend ollama `
        --model qwen2.5:1.5b `
        --dataset data/locomo10.json `
        --retrieve_k $k `
        --output "qwen2.5_1.5b_k$k.json"
}
```

> Since memories are cached after the first run, the k-sweep only re-executes the QA step, making it computationally efficient.

---

## Categories Information

The LoCoMo dataset contains the following categories:

* Category 1: Multi-hop
* Category 2: Temporal
* Category 3: Open-domain
* Category 4: Single-hop
* Category 5: Adversarial

For more details about the categories, please refer to [this GitHub issue](https://github.com/snap-research/locomo/issues/6).

## Analysis Scripts

Two additional scripts are provided for post-processing results:

### `statistic_metric_all_runs.py`

Computes mean and standard deviation across multiple runs for each category (F1 and BLEU-1), producing the results in the format used in the paper's reproduction table. Add the output filenames from your runs to the list inside the script before executing.

```bash
python statistic_metric_all_runs.py
```

### `statistic_k_retriever.py`

Generates the k-sweep bar charts comparing F1 and BLEU-1 across different values of `k` for each category. Add the output filenames from your k-sweep runs to the list inside the script before executing.

```bash
python statistic_k_retriever.py
```

---

## Key Arguments

| Argument | Description | Default |
|---|---|---|
| `--backend` | Inference backend: `openai`, `ollama`, `vllm` | `openai` |
| `--model` | Model name (e.g., `qwen2.5:1.5b`) | `gpt-4o-mini` |
| `--dataset` | Path to dataset file | `data/locomo10.json` |
| `--output` | Path to save results JSON | `None` |
| `--retrieve_k` | Number of memories retrieved per query | `10` |
| `--ratio` | Fraction of dataset to evaluate | `1.0` |

---
