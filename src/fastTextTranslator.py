import os
import numpy as np
import glob
import hnswlib
import pickle
from dotenv import load_dotenv
from tqdm import tqdm
from typing import Dict, List, Tuple
from string import digits, punctuation, whitespace

def build_hnsw_index(data_folder:str, index_file_path:str, word_map_file_path:str, id2word_file_path:str) -> None:
    points:List[np.ndarray] = []
    word2vec:Dict[str, np.ndarray] = {}
    id2word:Dict[int, Tuple[str, str]] = {}
    word_id:int = 0
    # Find all language vector files
    LANGS:list[str] = glob.glob(os.path.join(data_folder, "*.vec"))

    if not LANGS:
        print("Missing Language binary files.")
        return
    
    print("Loading models...")
    for lang_file in tqdm(LANGS):
        #Get language name from vector file.
        #--WARNING--#
        #Change if vec files do not have the default name
        language:str = os.path.basename(lang_file)[5:7]
        with open(lang_file, 'r', encoding='utf-8') as file:
            #Skip first line
            next(file)
            for line in file:
                parts:List[str] = line.split(" ")
                word:str = parts[0]
                #Load vector
                vector:np.ndarray = np.array([float(x) for x in parts[1:]])

                # In this case we only go from english to the other languages
                # Change this if you want the origin language to be different
                if language == "en":
                    word2vec[word] = vector
                else:
                    #Do not store non-letter words
                    if (
                        any(p in word for p in punctuation)
                        or any(p in word for p in whitespace)
                        or any(p in word for p in digits)
                    ):
                        continue

                    # Every word in id2word is stored as a tuple, this allows us to determine language output later.
                    id2word[word_id] = (language, word)
                    points.append(vector)
                    word_id += 1
    
    print("Optimizing language data...")
    points_np:np.ndarray = np.array(points, dtype=np.float32)

    #Get model dimension, which is shared by all models
    dimensions = len(points[0])

    
    print("Creating index...")
    #Cosine is the best method for word proximity.
    hnsw_index:hnswlib.Index = hnswlib.Index(space='cosine', dim=dimensions)
    #ef construction of 500 to improve neighbor accuracy
    hnsw_index.init_index(max_elements=len(points), ef_construction=500)
    hnsw_index.add_items(points_np, np.arange(len(points_np)))

    #Save files
    print("Saving index...")
    hnsw_index.save_index(index_file_path)
    print("Saving word maps...")
    with open(word_map_file_path, "wb") as file:
        pickle.dump(word2vec, file)
    with open(id2word_file_path, 'wb') as file:
        pickle.dump(id2word, file)
    print("Done!")

def translate():
    #CONSTANTS
    load_dotenv()
    DATA_FOLDER:str = os.getenv("DATA_FOLDER", "")
    MODEL_DIMENSIONS:int = int(os.getenv("MODEL_DIMENSIONS", "0"))
    INDEX_FILE_PATH:str = os.getenv("INDEX_FILE_PATH", "")
    WORD_MAP_FILE_PATH = os.getenv("WORD_MAP_FILE_PATH", "")
    ID2WORD_FILE_PATH = os.getenv("ID2WORD_FILE_PATH", "")

    if not DATA_FOLDER:
        print("Missing Data Folder path.")
    elif MODEL_DIMENSIONS == 0:
        print("Missing model dimensions.")
    elif not INDEX_FILE_PATH:
        print("Missing Hierarchical Navigable Small Worlds index file name.")
    elif not INDEX_FILE_PATH:
        print("Missing Index file path.")
    elif not WORD_MAP_FILE_PATH:
        print("Missing Word map file path.")
    elif not ID2WORD_FILE_PATH:
        print("Missing Id to word map file path.")
    else:
        data_exists = os.path.isfile(INDEX_FILE_PATH) and os.path.isfile(WORD_MAP_FILE_PATH) and os.path.isfile(ID2WORD_FILE_PATH)
        if not data_exists:
            print("Hierarchical Navigable Small Worlds index not present. Building...")
            build_hnsw_index(DATA_FOLDER, INDEX_FILE_PATH, WORD_MAP_FILE_PATH, ID2WORD_FILE_PATH)

        print("Loading data from filesystem...")
        hnsw_index = hnswlib.Index(space='cosine', dim=MODEL_DIMENSIONS)
        hnsw_index.load_index(INDEX_FILE_PATH)

        with open(WORD_MAP_FILE_PATH, "rb") as file:
            word_map:Dict[str, np.ndarray] = pickle.load(file)

        with open(ID2WORD_FILE_PATH, 'rb') as file:
            id2word:Dict[int, Tuple[str, str]] = pickle.load(file)

        word:str = input("Enter your word, enter -1 to exit:\n")

        while word != "-1":
            # Get an embedding for the given word
            embedding = word_map.get(word)
            if embedding is None:
                print(f"Word not recognized: {word}\n")
                word = input("Enter your word, enter -1 to exit:\n")
                continue
            
            labels, _ = hnsw_index.knn_query(embedding, k=100)
            spanish:bool = False
            chinese:bool = False
            # Print the results
            for word_id in labels[0]:
                    # We know that the first two characters of the value is the language code
                    # from when we built the index.
                    language:str
                    translation:str
                    language, translation = id2word[word_id]
                    #Get best results
                    if language == "es" and not spanish:
                        print(f"Language: {language}, Translation: {translation}")
                        spanish = True
                    elif language == "zh" and not chinese:
                        print(f"Language: {language}, Translation: {translation}")
                        chinese = True
                    elif spanish and chinese:
                        break
                
            word = input("Enter the word you want to translate from english to spanish-chinese. Enter -1 to exit:\n")