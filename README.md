# CaL-VCD: Candidate-Aware Localized Visual Contrastive Decoding for Hallucination Mitigation

THIS HAS BEEN TESTED WITH THE MODELS ON THE BENCHMARKS, AND IT WORKS FINE I.E. 
python evaluation.py \
  --benchmark pope \
  --config benchmark_config.yaml \
  --adapter llava_hf \
  --model_id llava-hf/llava-1.5-7b-hf \
  --torch_dtype float16 \
  --methods cal_vcd \
  --run_name llava_cal_vcd \
  --max_items 1 \
  --output_dir outputs \
  --run_eval \
  --save_diagnostics \
  --show_generate_output

**BASICALLY, IT WORKS, YOU JUST NEED TO GET THE BENCHMARK LAYOUT CORRECT, AND THE MODEL INSTALLATION CORRECT. DO THIS WHEN YOU COME BACK**

**REINSTALL BENCHMARK AND MODELS**


EACH BENCHMARK HAS BEEN TESTED WITH EACH DIFFERENT MODEL, IT WORKS

HOWEVER, IN A NEW ENVIROMENT, THE BENCHMARK NEEDS TO BE REINSTALLED, SO DO THE MODELS

ONCE YOU START THIS AGAIN, FIX IT SO ITS LAID OUT LIKE THIS, OR SOMETHING LIKE THIS:




# Benchmark directory layout of WHAT I WANT IT TO BE - WHAT IT SHOULD BE BUILT LIKE WHEN I START THIS PROJECT AGAIN (or something like this anyway)

All benchmark datasets should be stored outside the CaL-VCD source package under one common benchmark root:

```text
data/benchmarks/
├── amber/
│   ├── AMBER/                                  # Official AMBER Git repository
│   │   ├── data/
│   │   │   ├── query/
│   │   │   │   ├── query_generative.json
│   │   │   │   └── query_discriminative.json
│   │   │   ├── annotations.json
│   │   │   ├── relation.json
│   │   │   ├── safe_words.txt
│   │   │   └── metrics.txt
│   │   └── ...
│   └── images/                                 # Official AMBER images
│
├── aokvqa/
│   └── annotations/
│       ├── aokvqa_v1p0_train.json
│       ├── aokvqa_v1p0_val.json
│       ├── aokvqa_v1p0_test.json
│       ├── large_vocab_train.csv
│       └── specialized_vocab_train.csv
│
├── chair/
│   ├── synonyms.txt
│   └── splits/
│       └── coco_val_20_seed42.json              # Optional fixed image split
│
├── coco/
│   ├── 2014/
│   │   ├── val2014/
│   │   │   ├── COCO_val2014_000000000042.jpg
│   │   │   └── ...
│   │   └── annotations/
│   │       ├── captions_train2014.json
│   │       ├── captions_val2014.json
│   │       ├── instances_train2014.json
│   │       ├── instances_val2014.json
│   │       ├── person_keypoints_train2014.json
│   │       └── person_keypoints_val2014.json
│   │
│   └── 2017/
│       ├── val2017/
│       │   ├── 000000000139.jpg
│       │   └── ...
│       └── annotations/
│           ├── captions_val2017.json
│           └── instances_val2017.json
│
├── mme/
│   └── MME_Benchmark_release_version/
│       ├── artwork/
│       ├── celebrity/
│       ├── code_reasoning/
│       ├── color/
│       ├── commonsense_reasoning/
│       ├── count/
│       ├── existence/
│       ├── landmark/
│       ├── numerical_calculation/
│       ├── OCR/
│       ├── position/
│       ├── posters/
│       ├── scene/
│       └── text_translation/
│
├── mmhal/
│   └── mmhal-bench_with_image.jsonl
│
├── mmstar/
│   ├── annotations/
│   │   └── mmstar_val.jsonl
│   └── images/
│       └── ...
│
└── pope/
    ├── POPE/                                    # Optional official POPE repository
    └── annotations/
        ├── coco_pope_random.json
        ├── coco_pope_popular.json
        └── coco_pope_adversarial.json
```


# LAYOUT ON THE ISAMBARD


```text
/home/u6lq/robert.u6lq/projects/halluc/data/benchmarks/
├── amber/ (symlinked)
│   ├── data/
│   │   ├── query_discriminative.json
│   │   │   -> /home/u6lq/robert.u6lq/projects/halluc/amber/AMBER/data/query/query_discriminative.json
│   │   └── query_generative.json
│   │       -> /home/u6lq/robert.u6lq/projects/halluc/amber/AMBER/data/query/query_generative.json
│   └── images
│       -> /home/u6lq/robert.u6lq/projects/halluc/amber/images
│
├── aokvqa/
│   ├── USES_COCOS_val2017.md
│   ├── aokvqa_v1p0_test.json
│   ├── aokvqa_v1p0_train.json
│   ├── aokvqa_v1p0_val.json
│   ├── large_vocab_train.csv
│   └── specialized_vocab_train.csv
│
├── chair/
│   └── coco_val_20_seed42.json
│
├── coco/
│   ├── annotations/
│   │   ├── captions_train2014.json
│   │   ├── captions_val2014.json
│   │   ├── instances_train2014.json
│   │   ├── instances_val2014.json
│   │   ├── person_keypoints_train2014.json
│   │   └── person_keypoints_val2014.json
│   ├── annotations_trainval2014.zip
│   ├── val2014/
│   │   └── annotations -> ../annotations
│   ├── val2017/
│   └── val2017.zip
│
├── mme/
│   ├── MME_Benchmark_release_version/
│   │   ├── artwork/
│   │   ├── celebrity/
│   │   ├── code_reasoning/
│   │   ├── color/
│   │   ├── commonsense_reasoning/
│   │   ├── count/
│   │   ├── existence/
│   │   ├── landmark/
│   │   ├── numerical_calculation/
│   │   ├── OCR/
│   │   ├── position/
│   │   ├── posters/
│   │   ├── scene/
│   │   └── text_translation/
│   └── MME_Benchmark_release_version.zip
│
├── mmhal-bench/
│   ├── decoded_images/
│   └── mmhal-bench_with_image.jsonl
│
├── mmstar/
│   ├── 2007_1231_CONVERTED_THEIR_HF_DATASET_TO_JSON.md
│   ├── images/
│   └── mmstar_val.jsonl
│
└── pope/
    ├── agla/
    │   ├── coco_pope_adversarial_agla.jsonl
    │   ├── coco_pope_popular_agla.jsonl
    │   ├── coco_pope_random_agla.jsonl
    │   └── coco_pope_random_max5_agla.jsonl
    ├── coco/
    │   ├── coco_pope_adversarial.json
    │   ├── coco_pope_popular.json
    │   └── coco_pope_random.json
    └── val2014 -> ../coco/val2014
```

AFTER THIS, IS SET UP, USE THE SECOND environment.yml



ALSO, SET UP THE MODELS AGAIN