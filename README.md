# fastText-Translator
FastText‑based word translator that gives you a 2D representation of how close words from one language are to those of another in the FastText vector space.
The purpose of this project is to visualize how the meanings of words relate to each other across multiple languages.

## Requirements
- [Python 3.11.9 or greater](https://www.python.org/downloads/)
- [Microsoft Visual C++ 14.0 or greater](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
- Download at least 2 [origin to target(s)] [fastText Aligned Vectors](https://fasttext.cc/docs/en/aligned-vectors.html) (Do not change their names)

### Dependencies
- Numpy
- hnswlib Python library
- Scikit-learn
- Matplotlib
- Dotenv
- tqdm

## Setup
- Install requirements.
- Install dependencies.
- Create a `.env` file and place it in the same folder as the `main.py`. Then add the following variables to it and fill them:
```
DATA_FOLDER="" #Where your .vec files are.
MODEL_DIMENSIONS="" #The number of dimensions your word embeddings have.
INDEX_FILE_PATH="" #The path to store your hnsw index. (i.e., "./data/hnsw_index.idx")
WORD_MAP_FILE_PATH="" #The path to store your word to embedding map. (i.e., "./data/word2vec.pkl")
ID2WORD_FILE_PATH="" #The path to store your id to word map. (i.e., "./data/id2word.pkl")
ORIGIN_LANG="" #The language of origin's name from your vector. (i.e., "en")
TARGET_LANGS="" #A string of target languages separated by spaces. (i.e., "es zh")
MAX_TRANSLATIONS="" #Maximum number of translations to print.
```
- Run `main.py`

Inspired on the translation example [Instant-distance-py](https://github.com/djc/instant-distance/tree/main/instant-distance-py) by [Dirkjan Ochtman](https://github.com/djc)
