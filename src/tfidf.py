import math
from document import Document


def computeDF(docs: list[Document]) -> dict[str, int]:
    """Tinh tan suat tai lieu (Document Frequency - DF) cho tung tu trong tap du lieu.

    Args:
        docs: Danh sach cac tai lieu da co bang dem tu `termCount`.

    Returns:
        Tu dien anh xa moi tu sang so luong tai lieu chua tu do.
    """
    df: dict[str, int] = {}
    for doc in docs:
        for word, count in doc.termCount.items():
            df[word] = df.get(word, 0) + 1
    return df


def computeIDF(df: dict[str, int], totalDocsN: int) -> dict[str, float]:
    """Tinh trong so nghich dao tan suat tai lieu (IDF) co lam muot.

    Ap dung cong thuc ln((N + 1) / (df(t) + 1)) + 1 cho tung tu trong tu dien.

    Args:
        df: Tu dien tan suat tai lieu cua tung tu.
        totalDocsN: Tong so tai lieu hop le N trong tap du lieu.

    Returns:
        Tu dien anh xa moi tu sang gia tri IDF tuong ung; tra ve tu dien rong
        neu `totalDocsN <= 0`.
    """
    idf: dict[str, float] = {}
    if totalDocsN <= 0:
        return idf
    Ndouble = float(totalDocsN)
    for word, docFreq in df.items():
        idf[word] = math.log((Ndouble + 1.0) / (float(docFreq) + 1.0)) + 1.0
    return idf


def computeTFIDFAndNorm(docs: list[Document], idf: dict[str, float]) -> None:
    """Tinh vector trong so TF-IDF va chuan Euclid (L2 norm) truc tiep cho tung tai lieu.

    Cap nhat truong `weights` va `norm` tai cho (in-place) cho moi phan tu trong `docs`.

    Args:
        docs: Danh sach cac doi tuong `Document` can tinh trong so.
        idf: Tu dien gia tri IDF cua toan bo tu vung.
    """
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