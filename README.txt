INFORMATION RETRIEVAL SYSTEM ASSIGNMENT
=========================================

PROJECT TITLE
-------------
Python-Based TF-IDF Information Retrieval and Document Ranking System

OBJECTIVE
---------
Build an information retrieval system that accepts a user query and ranks exactly
30 text documents according to their relevance. The retrieval calculations are
implemented manually in Python using TF, DF, IDF, TF-IDF and Cosine Similarity.

DATASET
-------
Exactly 30 educational text documents are included in the datasets/ folder.
Topics include Artificial Intelligence, Machine Learning, Deep Learning, NLP,
Computer Vision, Robotics, IoT, Networks, Cybersecurity, Cloud Computing,
DBMS, Data Science, Software Engineering, Web Development, Mobile Computing,
Operating Systems, Distributed Systems, Blockchain, Information Retrieval,
Recommender Systems, Big Data, Edge Computing, Quantum Computing, AR/VR,
HCI, Bioinformatics, FinTech, Autonomous Vehicles, Smart Cities and DevOps.

METHODOLOGY
-----------
1. Load the 30 .txt documents.
2. Convert text to lowercase.
3. Remove punctuation and common stop words.
4. Calculate Term Frequency (TF).
5. Calculate Document Frequency (DF).
6. Calculate Inverse Document Frequency (IDF).
7. Calculate TF-IDF for every term in every document.
8. Convert the user query to a TF-IDF vector.
9. Calculate cosine similarity between the query and every document.
10. Sort documents by similarity in descending order.
11. Display the most and least relevant documents.
12. Save detailed calculation tables to outputs/.

FORMULAS
--------
TF(t,d) = count(t,d) / total_terms(d)

DF(t) = number of documents containing term t

IDF(t) = log(N / DF(t))

TF-IDF(t,d) = TF(t,d) * IDF(t)

Cosine Similarity(A,B) = (A.B) / (|A| * |B|)

Range = Maximum Similarity - Minimum Similarity

RUN
---
Open a terminal in this folder and run:

python information_retrieval.py

Example:
machine learning algorithms

Type 'exit' to stop.

OUTPUTS
-------
outputs/tf_results.csv
    Term frequency of every vocabulary term across all 30 documents.

outputs/idf_results.csv
    Document frequency and IDF value for every term.

outputs/tfidf_results.csv
    TF-IDF weights for every term/document pair.

outputs/cosine_similarity_results.csv
    Ranked documents, cosine scores and matching query terms.

outputs/range_results.txt
    Maximum score, minimum score, range, and most/least relevant documents.

outputs/sample_output.txt
    Ready-to-use sample ranking output for the default query.

DESIGN NOTE
-----------
The retrieval mathematics is implemented manually without scikit-learn so that
the TF, IDF, TF-IDF and cosine similarity steps are directly visible and
explainable during an assignment review.

REQUIREMENTS
------------
Python 3.9 or newer. Only Python standard-library modules are used.
