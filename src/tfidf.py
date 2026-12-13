import math
from document import Document


def computeDF(docs: list[Document]) -> dict[str, int]:
    df: dict[str, int] = {}
    for doc in docs:
        for word, count in doc.termCount.items():
            df[word] = df.get(word, 0) + 1
    return df


def computeIDF(df: dict[str, int], totalDocsN: int) -> dict[str, float]:
    idf: dict[str, float] = {}
    if totalDocsN <= 0:
        return idf
    Ndouble = float(totalDocsN)
    for word, docFreq in df.items():
        idf[word] = math.log((Ndouble + 1.0) / (float(docFreq) + 1.0)) + 1.0
    return idf


def computeTFIDFAndNorm(docs: list[Document], idf: dict[str, float]) -> None:
    for doc in docs:
        doc.weights.clear()
        doc.norm = 0.0

        if doc.tokenCount <= 0:
            continue
        sumSquares = 0.0
        for word, count in doc.termCount.items():
            tf = float(count) / float(doc.tokenCount)
            wordIdf = idf[word]
            weight = tf * wordIdf
            doc.weights[word] = weight
            sumSquares += weight * weight
        doc.norm = math.sqrt(sumSquares)