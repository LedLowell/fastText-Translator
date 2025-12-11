import os
import numpy as np
import glob
import hnswlib
import pickle
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from dotenv import load_dotenv
from tqdm import tqdm
from typing import Dict, List, Tuple
from string import digits, punctuation, whitespace

def build_hnsw_index(index_file_path:str, word_map_file_path:str, id2word_file_path:str) -> None:
    '''
    Builds and saves the necessary files to use the fastText Translator.
    
    Parameters:
        index_file_path (str):
            The path to store the generated index.
        word_map_file_path (str):
            The path to store the generated word to embedding map.
        id2word_file_path (str):
            The path to store the generated word to embedding map.
    '''
    #CONSTANTS
    #These depend on calling load_dotenv beforehand.
    DATA_FOLDER:str = os.getenv("DATA_FOLDER", "")
    ORIGIN_LANG:str = os.getenv("ORIGIN_LANG", "")

    if not DATA_FOLDER:
        print("Missing Vectors Data Folder path.")
        return
    elif not ORIGIN_LANG:
        print("Missing origin language string.")
        return

    #VARIABLES
    points:List[np.ndarray] = []
    word2vec:Dict[str, np.ndarray] = {}
    id2word:Dict[int, Tuple[str, str, np.ndarray]] = {}
    word_id:int = 0
    #Find all language vector files.
    LANGS:list[str] = glob.glob(os.path.join(DATA_FOLDER, "*.vec"))

    if not LANGS:
        print("Missing Language binary files.")
        return
    
    print("Loading models...")
    for lang_file in tqdm(LANGS):
        #Get language name from vector file.
        #--WARNING--#
        #Change if vec files do not have the default name.
        language:str = os.path.basename(lang_file)[5:7]
        with open(lang_file, 'r', encoding='utf-8') as file:
            #Skip first line
            next(file)
            for line in file:
                parts:List[str] = line.split(" ")
                word:str = parts[0]
                #Load vector
                vector:np.ndarray = np.array([float(x) for x in parts[1:]])

                # This program handles origin language to target languages only.
                if language == ORIGIN_LANG:
                    word2vec[word] = vector
                else:
                    #Do not store non-letter words.
                    if (
                        any(p in word for p in punctuation)
                        or any(p in word for p in whitespace)
                        or any(p in word for p in digits)
                    ):
                        continue

                    # Every word in id2word is stored as a tuple, this allows us to determine language output later.
                    id2word[word_id] = (language, word, vector)
                    points.append(vector)
                    word_id += 1
    
    print("Optimizing language data...")
    points_np:np.ndarray = np.array(points, dtype=np.float32)

    #Get model dimension, which is shared by all models.
    dimensions = len(points[0])

    
    print("Creating index...")
    #Cosine is the best method for word proximity.
    hnsw_index:hnswlib.Index = hnswlib.Index(space='cosine', dim=dimensions)
    #ef construction of 500 to improve neighbor accuracy.
    hnsw_index.init_index(max_elements=len(points), ef_construction=500)
    hnsw_index.add_items(points_np, np.arange(len(points_np)))

    #Save files.
    print("Saving index...")
    hnsw_index.save_index(index_file_path)
    print("Saving word maps...")
    with open(word_map_file_path, "wb") as file:
        pickle.dump(word2vec, file)
    with open(id2word_file_path, 'wb') as file:
        pickle.dump(id2word, file)
    print("Done!")

def translate() -> None:
    '''
    Loads the fastText Translator, builds its necessary files if they do not exist, and translates inputs from the user.
    '''
    #CONSTANTS
    load_dotenv() #ENV call.
    MODEL_DIMENSIONS:int = int(os.getenv("MODEL_DIMENSIONS", "0"))
    MAX_TRANSLATIONS:int = int(os.getenv("MAX_TRANSLATIONS", "0"))
    TARGET_LANGS:List[str] = os.getenv("TARGET_LANGS", "").split()
    INDEX_FILE_PATH:str = os.getenv("INDEX_FILE_PATH", "")
    WORD_MAP_FILE_PATH:str = os.getenv("WORD_MAP_FILE_PATH", "")
    ID2WORD_FILE_PATH:str = os.getenv("ID2WORD_FILE_PATH", "")
    INPUT_MESSAGE:str = "Enter the word you want to translate from english to spanish-chinese. Enter -1 to exit:\n"

    #Validate ENV Constants.
    if MODEL_DIMENSIONS == 0:
        print("Missing model dimensions.")
    elif not INDEX_FILE_PATH:
        print("Missing Hierarchical Navigable Small Worlds index file name.")
    elif not INDEX_FILE_PATH:
        print("Missing Index file path.")
    elif not WORD_MAP_FILE_PATH:
        print("Missing Word map file path.")
    elif not ID2WORD_FILE_PATH:
        print("Missing Id to word map file path.")
    elif not MAX_TRANSLATIONS:
        print("Missing maximum translations number.")
    elif not TARGET_LANGS:
        print("Missing target languages strings.")
    else:
        data_exists = os.path.isfile(INDEX_FILE_PATH) and os.path.isfile(WORD_MAP_FILE_PATH) and os.path.isfile(ID2WORD_FILE_PATH)
        if not data_exists:
            print("Hierarchical Navigable Small Worlds index not present. Building...\n")
            build_hnsw_index(INDEX_FILE_PATH, WORD_MAP_FILE_PATH, ID2WORD_FILE_PATH)
            #Reevaluate.
            data_exists = os.path.isfile(INDEX_FILE_PATH) and os.path.isfile(WORD_MAP_FILE_PATH) and os.path.isfile(ID2WORD_FILE_PATH)
            #Check building was successful.
            if not data_exists:
                print("Hierarchical Navigable Small Worlds index build failed.\n")
                exit(1)

        print("Loading data from filesystem...")
        hnsw_index = hnswlib.Index(space='cosine', dim=MODEL_DIMENSIONS)
        hnsw_index.load_index(INDEX_FILE_PATH)

        with open(WORD_MAP_FILE_PATH, "rb") as file:
            word_map:Dict[str, np.ndarray] = pickle.load(file)

        with open(ID2WORD_FILE_PATH, 'rb') as file:
            id2word:Dict[int, Tuple[str, str, np.ndarray]] = pickle.load(file)

        word:str = input(INPUT_MESSAGE)

        while word != "-1":
            #VARIABLES
            vec_to_reduce:List[np.ndarray] = []
            words_found:List[str] = []
            pca:PCA = PCA(n_components=2) #2 components to plot in 2 dimensions.

            #Get an embedding for the given word.
            embedding = word_map.get(word)
            if embedding is None:
                print(f"Word not recognized: {word}\n")
                word = input(INPUT_MESSAGE)
                continue
            
            print(f"\nThe vector representation for {word} is {embedding}\n")
            vec_to_reduce.append(embedding)
            words_found.append(word)

            labels, _ = hnsw_index.knn_query(embedding, k=100)
            #Print the results.
            for target_lang in TARGET_LANGS:
                print_count:int = 0
                for word_id in labels[0]:
                    language:str
                    translation:str
                    language, translation, vector = id2word[word_id]
                    #Get best results.
                    if language == target_lang:
                        print(f"Language: {language}, Translation: {translation}")
                        vec_to_reduce.append(vector)
                        words_found.append(translation)
                        print_count += 1
                    #Break after printing all translations.
                    if print_count >= MAX_TRANSLATIONS:
                        break
                print("\n")
                if print_count < MAX_TRANSLATIONS:
                    print(f"Unfortunately, {print_count} translations were found for {target_lang}.\n")
            
            #Reduce 300 dimensions to 2 dimensions to plot.
            coordinates:np.ndarray = pca.fit_transform(np.vstack(vec_to_reduce))

            #Plot original word.
            plt.figure(figsize=(8,6))
            first_word_found:str = words_found[0]
            x:float = coordinates[0, 0]
            y:float = coordinates[0, 1]
            plt.scatter(x, y, c="red", marker="o")
            plt.text(x+0.01, y+0.01, first_word_found, fontsize=12, fontname="Microsoft YaHei") #Font compatible with Chinese characters.

            #Plot translations.
            for index in range(1, len(words_found)):
                word_found:str = words_found[index]
                x:float = coordinates[index, 0]
                y:float = coordinates[index, 1]
                plt.scatter(x, y, c="blue", marker="o")
                plt.text(x+0.01, y+0.01, word_found, fontsize=12, fontname="Microsoft YaHei") #Font compatible with Chinese characters.

            plt.title("Word embeddings projected to 2D")
            plt.xlabel("x-coordinate")
            plt.ylabel("y-coordinate")
            plt.grid(True)
            plt.show()
    
            word = input(INPUT_MESSAGE)
        exit(0)
    exit(1)