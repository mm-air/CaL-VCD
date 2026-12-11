# CaL-VCD: Candidate-Aware Localized Visual Contrastive Decoding for Hallucination Mitigation

> **Current repository status**
>
> LLaVA-HF, InstructBLIP, and Qwen3-VL are currently supported by the evaluation pipeline for the CaL-VCD method. MiniGPT-4 integration is included in the repository but is still requires mild fixing for the repository, as this model is a lot more manual


## Abstract

Vision-language models can produce responses that are fluent and plausible but insufficiently grounded in the visual input. CaL-VCD (**Candidate-Aware Localized Visual Contrastive Decoding**) is a decoding-time approach designed to reduce this form of hallucination without requiring model retraining.

At each decoding step, CaL-VCD measures candidate-level hesitation from probability variation across selected decoder layers and applies localized calibration only to hesitant candidates. For each selected candidate, it derives a candidate-conditioned visual mask, constructs a localized counterfactual image, and uses the resulting logit change to estimate localized visual sensitivity. An independent visual-null branch further suppresses high-confidence candidates whose probabilities persist under a uniform-gray visual-null input. 


## Method overview

![CaL-VCD Method Overview Diagram](docs/assets/figures/framework.png)

CaL-VCD operates during autoregressive decoding. The current implementation can be summarized in three main stages (see paper for more information):

### I. Build a shared candidate set

For the current generation step, the VLM produces its normal next-token logits. CaL-VCD selects the top-\(K\) candidate set from these original logits.

### II a. Hesitation-Gated Candidate-Localized Calibration
For candidates with high hesitation (hesitation between layers of the decoder), these are selected for localized counterfactual calibration. Each hesitant candidate tokens is temporarily appended to the generated sequence and passed through the model with attention output enabled.

The resulting visual attention is converted into a candidate-specific localization map. This provides an estimate of which visual regions are most relevant to that candidate. These are then used to produce candidate-specific localized contrastive effects $\Delta_{t,c}$.

### II b. Candidate Visual-Null Persistence Suppression

In parralel with branch IIa., To reduce the probabilities of potentially incorrect candidates that remain likely without image-specific evidence, this branch measures how strongly a candidates probability persists without image-specific content. This uses the same input, but replaces the image with a blank image to produce a new probability distribution. If a candidates probability persists, it is suppressed.

### III. Final Selection

Using the two branches, the original vocabulary probability distribution is updated, altering the probabilities of (only) the affected candidate tokens.

The next token is then selected with this adjusted probability distribtion (greedy decoding by default)


## Installation

### Requirements

- Linux is recommended.
- Conda or Miniforge must be installed and available in `PATH`.
- A CUDA-capable GPU is recommended for model evaluation.
- Git is required for cloning the repository and some external resources.

### Recommended installation

Clone the repository:

```bash
git clone https://github.com/mm-air/CaL-VCD
cd CaL-VCD
```

Make the setup script executable:

```bash
chmod +x setup.sh
```

Run the setup:

```bash
./setup.sh
```

The setup script is the recommended installation route. It:

1. Creates the `calvcd` Conda environment from `environment.yml` if it does not already exist.
2. Activates the environment inside the setup process.
3. Installs/checks the additional runtime assets required by the project
4. Downloads the supported benchmark datasets.
5. Validates the benchmark installation.


Optionally, you can also run it so it also installs and configures the MiniGPT-4 model (this models installation is more manual compared to the other models):
```bash
./setup.sh --with-minigpt4 
```

When the script finishes, activate the environment in the current terminal:

```bash
conda activate calvcd
```

> `setup.sh` can activate the environment while it is running, but a child shell cannot leave the parent terminal inside that environment after the script exits.

> **Note** If setup.sh is ran, it will consume a MINIMUM of ~10GB for the environment, assets, and benchmarks. This will be even larger if *--with-minigpt4* is also used. If you only wish to install the environment to test the method, see the next subsection below.

### Manual installation

As mentioned in the note above, due to the size of certain items, it is also optional to just run scripts manually.

Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate calvcd
```

Install/check additional environment assets:

```bash
python setup/setup_environment_assets.py
```

Download all benchmark resources:

```bash
python setup/setup_benchmarks.py download all
```

Validate the benchmark installation:

```bash
python setup/setup_benchmarks.py check all --strict
```

LLaVA-HF, InstructBLIP, and Qwen3-VL do **not** require a separate model-download script. Their Hugging Face model files are downloaded automatically on first use and then reused from the local Hugging Face cache.

MiniGPT-4 uses a separate external repository, checkpoint, and Vicuna model. A dedicated helper is provided:

```bash
python setup/setup_minigpt4.py
```

## Data

Once installed (either automatically through ```setup.sh``` or manually through ```setup_benchmarks.py```), benchmark resources are stored under:

```text
data/benchmarks/
```

This is done to try and standardise the required resources where possible, and allow the evaluation to work effectively under identical conditions.

The current evaluation pipeline supports the following benchmarks:

| Benchmark | Type |
|---|---|
| **[AMBER-G](https://arxiv.org/abs/2311.07397)** | Generative |
| **[AMBER-D](https://arxiv.org/abs/2311.07397)** | Discriminative |
| **[POPE](https://arxiv.org/abs/2305.10355)** | Discriminative |
| **[MME](https://arxiv.org/abs/2306.13394v3)** | Discriminative |
| **[CHAIR](https://aclanthology.org/anthology-files/pdf/D/D18/D18-1437.pdf)** | Generative |
| **[MMHal-Bench](https://arxiv.org/abs/2309.14525)** | Generative |
| **[MMStar](https://arxiv.org/abs/2403.20330)** | Discriminative |
| **[A-OKVQA](https://arxiv.org/abs/2206.01718)** | Discriminative |

The benchmark installer downloads and standardizes the required resources where possible:

Dataset paths and benchmark-specific options are defined in:

```text
benchmark_config.yaml
```

Benchmark data files is not committed to the repository.

## Models
There are currently 4 supported models for this method
- [LLaVA-1.5](https://arxiv.org/abs/2310.03744)
- [InstructBLIP](https://arxiv.org/abs/2305.06500)
- [MiniGPT-4](https://arxiv.org/abs/2304.10592)
- [Qwen3-VL (Instruct Version)](https://arxiv.org/abs/2511.21631)

These models where chosen due to being established models within hallucination mitigation design, or for being relatively newer (Qwen3-VL)

## Running experiments

The main evaluation entry point is:

```text
evaluation.py
```

A typical command specifies:

- ```--benchmark```: The benchmark wanting to be evaluated
- ```--config```: Benchmark Configuration. Should be ```benchmark_config.yaml``` by default, and includes benchmark file paths, max number of tokens, prompts (unless included in the benchmark themselves), etc.
- ```--adapter```: Model Adapter. As each model exposes things like attention differently, there needs to be an adapter for each main model type. There is one model adapter for each of the main models types supported (4 total), stored within ```model_adapters/```
- ```--model_id```: Model Identifier. The model ID used by huggingface to allow the model to be retrieved. If running for the first time, the model will be downloaded.
- ```--methods```: decoding method. Default is greedy decoding with cal_vcd enabled (```cal_vcd```). Replace ```cal_vcd``` with ```greedy``` for standard decoding baseline. (This also supports decoding method ```top_p``` and its respective ```cal_vcd_top_p``` for further testing)
- ```--output_dir```: Output Directory. Where the outputs will be saved. This will include the generated outputs, the benchmark results (if ```--run_eval``` is enabled), the timings, etc. Will save most results in ```*.json``` format
- ```--run_eval```: Evaluate responses. After generating the outputs, this allows the responses to be evaluated on the relevant metrics for that benchmark.

When the ```evaluation.py``` script is ran, it calls upon the relevant benchmark chosen by the user with ```--benchmark```, then (if enabled with ```--run_eval```) having their respective evaluation scripts activated. Each benchmark has its own evaluation script (stored under ```benchmark_modules/```), with most of these are very similar or the same as their original evaluation scripts, but only changed for compatability

Here is some examples of ```evaluation.py``` being called for each supported model:

### LLaVA-HF

```bash
python evaluation.py \
  --benchmark pope \
  --config benchmark_config.yaml \
  --adapter llava_hf \
  --model_id llava-hf/llava-1.5-7b-hf \
  --torch_dtype float16 \
  --methods cal_vcd \
  --output_dir outputs \
  --run_eval
```

### InstructBLIP

```bash
python evaluation.py \
  --benchmark pope \
  --config benchmark_config.yaml \
  --adapter instructblip_hf \
  --model_id Salesforce/instructblip-vicuna-7b \
  --torch_dtype float16 \
  --methods cal_vcd \
  --output_dir outputs \
  --run_eval
```

### Qwen3-VL

```bash
python evaluation.py \
  --benchmark pope \
  --config benchmark_config.yaml \
  --adapter qwen3_vl_hf \
  --model_id Qwen/Qwen3-VL-8B-Instruct \
  --torch_dtype bfloat16 \
  --methods cal_vcd \
  --output_dir outputs \
  --run_eval
```

### MiniGPT-4

```bash
python evaluation.py \
  --benchmark pope \
  --config benchmark_config.yaml \
  --adapter minigpt4_official \
  --model_id minigpt4 \
  --minigpt4_repo_path external/MiniGPT-4 \
  --minigpt4_cfg_path external/MiniGPT-4/eval_configs/minigpt4_eval_calvcd.yaml \
  --minigpt4_device cuda:0 \
  --torch_dtype float16 \
  --methods cal_vcd \
  --output_dir outputs \
  --run_eval
```

### Small smoke test

Before running a full benchmark, a single-item test can be useful using ``--max_items 1`` to test it works:

```bash
python evaluation.py \
  --benchmark pope \
  --config benchmark_config.yaml \
  --adapter llava_hf \
  --model_id llava-hf/llava-1.5-7b-hf \
  --torch_dtype float16 \
  --methods cal_vcd \
  --max_items 1 \
  --output_dir outputs \
  --run_eval \
  --show_generate_output
```

Use ```--save_diagnostics``` to retain CaL-VCD diagnostic information, and ```--show_generate_output``` to display generation output during a run.


Additional settings are also available within the code. See either the code or the paper itself (and its supplementary material) for more information


## Acknowledgements

### Development
The authors acknowledge the use of resources provided by the Isambard-AI National AI Research Resource (AIRR). Isambard-AI is operated by the University of Bristol and is funded by the UK Government’s Department for Science, Innovation and Technology (DSIT) via UK Research and Innovation; and the Science and Technology Facilities Council [ST/AIRR/I-A-I/1023].

>McIntosh-Smith, S., Alam S. R. and Woods, C. (2024). "Isambard-AI: a leadership class supercomputer optimised specifically for Artificial Intelligence". https://doi.org/10.48550/arXiv.2410.11199

### Previous work
This project builds upon and is inspired by prior research on training-free hallucination mitigation in vision-language models, particularly the following works:
- [VCD](https://arxiv.org/abs/2311.16922)
- [PAI](https://arxiv.org/abs/2407.21771)
- [CHASD](https://arxiv.org/abs/2605.23344v1) (*Code Unavailable*)

## Citation

```bibtex
@misc{chandler2026calvcdcandidateawarelocalizedvisual,
      title={CaL-VCD: Candidate-Aware Localized Visual Contrastive Decoding for Hallucination Mitigation}, 
      author={Robert Chandler and Luoxiao Yang and Xueli Chen and Moi Hoon Yap and Xinqi Fan},
      year={2026},
      eprint={2612.16828},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.16828}, 
}
```
