# Waraq

Waraq (ورق, "page") is open Urdu Nastaliq OCR for newspaper articles and printed book lines. The model has 2B parameters, runs on your own computer, and is free for commercial use.

```bash
pip install git+https://github.com/Hamikha/waraq
waraq article.jpg
```

The first run downloads the model (about 2.5 GiB) from [Hugging Face](https://huggingface.co/Hami23/waraq-urdu-ocr).

## Results

Character error rate in percent. Lower is better.

| Model | Commercial use | Newspaper, clear | Newspaper, low resolution | Printed lines (UTRSet-Real) | 1908 book, 9 regions |
|---|---|---:|---:|---:|---:|
| **Waraq** | yes | **4.89** | **10.17** | **12.55** | 33.00 |
| Qwen4-35B-A3B | yes | 7.32 | 12.42 | 17.80 | **26.19** |
| OmgItsAmmer v3 | yes | 7.71 | 11.54 | 17.42 | 70.16 |
| OmgItsAmmer v4nc | no | 7.28 | 11.84 | 8.19 | 27.07 |

Bold marks the best commercially usable model we tested in December 2026. The non-commercial OmgItsAmmer v4nc is clearly better on old books. The [model card](https://huggingface.co/Hami23/waraq-urdu-ocr) has word error rates, more models, confidence intervals, and how the tests were run.

## Install

You need Python 3.10 or newer and `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp).

| System | llama.cpp |
|---|---|
| Windows with an NVIDIA GPU | downloaded for you on the first run (about 640 MiB). Needs a driver with CUDA 13 support |
| macOS or Linux | `brew install llama.cpp` |
| Windows without an NVIDIA GPU | `winget install llama.cpp` |

You can also pass your own copy with `--server path/to/llama-server`. All published results come from Windows with an NVIDIA GPU and llama.cpp build b13526. Other systems should work but have not been tested. Reading a page without a GPU is slow.

## Use

Read one image and print the text:

```bash
waraq article.jpg
```

Read a folder and save one text file per image:

```bash
waraq scans --out texts
```

Print JSON, with a flag that shows whether a reading was cut off or got stuck in a loop:

```bash
waraq article.jpg --json
```

From Python:

```python
from waraq import load, read_file

with load() as reader:
    print(read_file(reader, "article.jpg")["text"])
```

Crop a full newspaper page into single articles first. The model was tested on cropped articles, lines, and book regions.

## Score your own images

Write one JSON record per line, with image paths relative to the file:

```json
{"image": "line1.png", "text": "correct text"}
```

```bash
waraq-score labels.jsonl --save readings.jsonl
```

This is the scoring code behind the numbers above.

## How it works

1. Small text is enlarged, up to four times.
2. The model reads the image. Decoding is greedy, so the same image gives the same text on the same setup.
3. If the reading repeats itself or runs too long, the image is cut into horizontal strips and read again.

## Limits

- It can write a fluent word that is not on the page. Check names, numbers, and anything important.
- On low-resolution images it can skip or repeat lines.
- Old books are still hard: about one character in eight is wrong on UTRSet-Real lines.
- Handwriting, tables, signs, and mixed Urdu and English pages were not tested.

## Tests

```bash
python -m unittest discover -s tests
```

## License

Apache-2.0 for the code and the model. See [THIRD_PARTY.md](THIRD_PARTY.md) for the tools, data, and test sets we used.
