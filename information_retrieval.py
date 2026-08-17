"""
Information Retrieval Assignment
Manual implementation of TF, DF, IDF, TF-IDF and Cosine Similarity.
Exactly 30 text documents are ranked against a user query.
No scikit-learn is used for the retrieval calculations.
"""

from pathlib import Path
from collections import Counter
import csv, math, re

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "outputs"

STOP_WORDS = {
    'a','about','above','after','again','against','all','am','an','and','any','are','as','at',
    'be','because','been','before','being','below','between','both','but','by','can','could',
    'did','do','does','doing','down','during','each','few','for','from','further','had','has',
    'have','having','he','her','here','hers','herself','him','himself','his','how','i','if',
    'in','into','is','it','its','itself','just','me','more','most','my','myself','no','nor',
    'not','of','off','on','once','only','or','other','our','ours','ourselves','out','over',
    'own','same','she','should','so','some','such','than','that','the','their','theirs','them',
    'themselves','then','there','these','they','this','those','through','to','too','under',
    'until','up','very','was','we','were','what','when','where','which','while','who','whom',
    'why','with','would','you','your','yours','yourself','yourselves'
}

def preprocess(text):
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [word for word in text.split() if word not in STOP_WORDS]

def load_documents():
    files = sorted(DATA_DIR.glob("*.txt"))
    if len(files) != 30:
        raise ValueError(f"Expected exactly 30 text documents, found {len(files)}.")
    return {f.name: preprocess(f.read_text(encoding="utf-8")) for f in files}

def calculate_tf(tokens):
    counts = Counter(tokens)
    total = len(tokens)
    return {term: count / total for term, count in counts.items()} if total else {}

def calculate_df(doc_tokens):
    df = Counter()
    for tokens in doc_tokens.values():
        for term in set(tokens):
            df[term] += 1
    return dict(df)

def calculate_idf(df, number_of_documents):
    return {term: math.log(number_of_documents / freq)
            for term, freq in df.items()}

def calculate_tfidf(tf, idf):
    return {term: value * idf.get(term, 0.0)
            for term, value in tf.items()}

def cosine_similarity(vector_a, vector_b):
    keys = set(vector_a) | set(vector_b)
    dot = sum(vector_a.get(k,0.0) * vector_b.get(k,0.0) for k in keys)
    magnitude_a = math.sqrt(sum(v*v for v in vector_a.values()))
    magnitude_b = math.sqrt(sum(v*v for v in vector_b.values()))
    return dot / (magnitude_a * magnitude_b) if magnitude_a and magnitude_b else 0.0

def rank_documents(query, doc_tokens, idf, tfidf):
    query_tokens = preprocess(query)
    query_tf = calculate_tf(query_tokens)
    query_vector = calculate_tfidf(query_tf, idf)

    ranked = []
    for name, tokens in doc_tokens.items():
        document_vector = {term: tfidf[name].get(term, 0.0) for term in idf}
        score = cosine_similarity(query_vector, document_vector)
        matched = sorted(set(query_vector) & set(tokens))
        ranked.append((name, score, matched))
    return sorted(ranked, key=lambda x: (-x[1], x[0]))

def save_results(query, ranked, tf_all, df, idf, tfidf_all):
    OUTPUT_DIR.mkdir(exist_ok=True)
    files = sorted(DATA_DIR.glob("*.txt"))

    with open(OUTPUT_DIR/"tf_results.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["Term"]+[p.name for p in files])
        for term in sorted(tf_all):
            w.writerow([term]+[tf_all[term].get(p.name,0.0) for p in files])

    with open(OUTPUT_DIR/"idf_results.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["Term","Document Frequency","IDF"])
        for term in sorted(idf):
            w.writerow([term,df[term],idf[term]])

    with open(OUTPUT_DIR/"tfidf_results.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["Term"]+[p.name for p in files])
        for term in sorted(idf):
            w.writerow([term]+[tfidf_all[p.name].get(term,0.0) for p in files])

    with open(OUTPUT_DIR/"cosine_similarity_results.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["Rank","Document","Similarity","Matching Terms"])
        for rank,(name,score,matched) in enumerate(ranked,1):
            w.writerow([rank,name,f"{score:.6f}",", ".join(matched)])

    scores=[r[1] for r in ranked]
    (OUTPUT_DIR/"range_results.txt").write_text(
        f"Query: {query}\nMaximum Similarity : {max(scores):.6f}\n"
        f"Minimum Similarity : {min(scores):.6f}\n"
        f"Range              : {max(scores)-min(scores):.6f}\n"
        f"Most Relevant Document: {ranked[0][0]}\n"
        f"Least Relevant Document: {ranked[-1][0]}\n",
        encoding="utf-8"
    )

def main():
    doc_tokens = load_documents()
    number_of_documents = len(doc_tokens)
    df = calculate_df(doc_tokens)
    idf = calculate_idf(df, number_of_documents)

    tf_all = {name: calculate_tf(tokens) for name,tokens in doc_tokens.items()}
    tfidf_all = {name: calculate_tfidf(tf,idf) for name,tf in tf_all.items()}

    print("\n" + "="*80)
    print("MANUAL TF-IDF INFORMATION RETRIEVAL SYSTEM")
    print("="*80)
    print(f"Loaded {number_of_documents} text documents.")
    print("Enter a query such as: machine learning algorithms")
    print("Type 'exit' to stop.\n")

    while True:
        query = input("Enter user query: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            print("Please enter a non-empty query.\n")
            continue

        ranked = rank_documents(query, doc_tokens, idf, tfidf_all)
        save_results(query, ranked, tf_all, df, idf, tfidf_all)

        print("\n" + "-"*80)
        print(f"QUERY: {query}")
        print("-"*80)
        print(f"{'Rank':<6}{'Document':<45}{'Similarity':>12}")
        print("-"*65)
        for rank,(name,score,matched) in enumerate(ranked,1):
            print(f"{rank:<6}{name:<45}{score:>12.6f}")

        print("\nMOST RELEVANT:")
        print(f"  {ranked[0][0]} | score={ranked[0][1]:.6f}")
        print(f"  Matching terms: {', '.join(ranked[0][2]) or 'none'}")

        print("\nLEAST RELEVANT:")
        print(f"  {ranked[-1][0]} | score={ranked[-1][1]:.6f}")

        scores=[r[1] for r in ranked]
        print(f"\nRange: {max(scores)-min(scores):.6f}")
        print("Detailed TF, IDF, TF-IDF, cosine and range results were saved in outputs/.\n")

if __name__ == "__main__":
    main()
