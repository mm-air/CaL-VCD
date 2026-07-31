# CaL-VCD: Candidate-Aware Localized Visual Contrastive Decoding for Hallucination Mitigation

NOTE: This code has just been updated to be fragmented, it wasnt fully tested in comparison to the originals, especially to do with evaluation benchmarks, and the models, please consider this

TEST EVERY POSSIBLE SCENARIO TO SEE IF WORKS, AND DO THIS FROM SCRATCH IN A NEW LOCATION I.E. NO MODELS, GET IT RUNNING CLEANLY. ALSO, GET THE BENCHMARK INSTALLATION SO THAT IT INSTALLS THE BENCHMARKS IN THE DESIGNED WAY


ONCE YOU START THIS AGAIN, FIX IT SO ITS LAID OUT LIKE THIS, OR SOMETHING LIKE THIS:

# Benchmark directory layout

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





AFTER THIS, IS SET UP, USE THE SECOND environment.yml



ALSO, SET UP THE MODELS AGAIN