from dataclasses import dataclass, field
import math
import time
from document import Document, readAllTxtFiles
from tokenizer import TokenSpan, loadStopWords, preprocess, tokenizeWithSpans
from tfidf import computeDF, computeIDF, computeTFIDFAndNorm


@dataclass
class QueryVector:
    weights: dict[str, float] = field(default_factory=dict)
    norm: float = 0.0
    unknownWords: list[str] = field(default_factory=list)
    isEmptyAfterPreprocess: bool = False


@dataclass
class SearchResult:
    documentId: int = -1
    score: float = 0.0
    snippet: str = ""


@dataclass
class SearchResponse:
    queryVec: QueryVector = field(default_factory=QueryVector)
    totalMatched: int = 0
    candidateCount: int = 0
    postingOps: int = 0
    elapsedMs: float = 0.0
    results: list[SearchResult] = field(default_factory=list)


def isAsciiSpace(c: str) -> bool:
    """Kiem tra mot ky tu co phai khoang trang thuoc bang ma ASCII hay khong.

    Args:
        c: Ky tu don can kiem tra.

    Returns:
        `True` neu `c` la ky tu khoang trang ASCII, nguoc lai `False`.
    """
    return c.isascii() and c.isspace()


def flattenWhiteSpace(raw: str) -> str:
    """Gop cac khoang trang ASCII lien tiep thanh mot dau cach va cat khoang trang hai dau.

    Args:
        raw: Chuoi van ban goc (co the chua xuong dong hoac nhieu khoang trang lien nhau).

    Returns:
        Chuoi da duoc lam phang thanh mot dong gon gang.
    """
    out: list[str] = []
    prevSpace = False
    for c in raw:
        if isAsciiSpace(c):
            if not prevSpace:
                out.append(' ')
                prevSpace = True
        else:
            out.append(c)
            prevSpace = False
    return "".join(out).strip(' ')


class SearchEngine:
    def __init__(self) -> None:
        """Khoi tao bo may tim kiem o trang thai chua nap du lieu."""
        self.isBuilt: bool = False
        self.skippedFilesCount: int = 0
        self.stopWords: set[str] = set()
        self.docs: list[Document] = []
        self.df: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[int]] = {}

    def getDocument(self) -> list[Document]:
        """Tra ve danh sach cac tai lieu hop le da nap."""
        return self.docs

    def getDF(self) -> dict[str, int]:
        """Tra ve bang tan suat tai lieu (DF) cua toan bo tu vung."""
        return self.df

    def getIDF(self) -> dict[str, float]:
        """Tra ve bang trong so IDF cua toan bo tu vung."""
        return self.idf

    def getStopWords(self) -> set[str]:
        """Tra ve tap hop tu dung hien dang duoc su dung."""
        return self.stopWords

    def getPostings(self) -> dict[str, list[int]]:
        """Tra ve chi muc dao (Inverted Index) anh xa tu khoa toi danh sach `documentId`."""
        return self.postings

    def getSkippedFilesCount(self) -> int:
        """Tra ve so luong tep bi bo qua do rong hoac chi chua tu dung."""
        return self.skippedFilesCount

    def build(self, folderPath: str, stopWordsPath: str) -> None:
        """Nap tap du lieu, tinh toan TF-IDF va xay dung chi muc dao cho bo may tim kiem.

        Xoa sach toan bo trang thai cu truoc khi xay dung lai tu dau.

        Args:
            folderPath: Duong dan thu muc chua cac tep `.txt` dau vao.
            stopWordsPath: Duong dan tep danh sach tu dung.

        Raises:
            RuntimeError: Neu khong mo duoc tep tu dung, thu muc khong hop le,
                hoac khong con tai lieu hop le nao sau khi tien xu ly.
        """
        self.isBuilt = False
        self.skippedFilesCount = 0
        self.stopWords.clear()
        self.docs.clear()
        self.df.clear()
        self.idf.clear()
        self.postings.clear()

        self.stopWords = loadStopWords(stopWordsPath)
        rawFiles = readAllTxtFiles(folderPath)

        for rf in rawFiles:
            tokens = preprocess(rf.content, self.stopWords)
            if not tokens:
                self.skippedFilesCount += 1
                continue
            doc = Document()
            doc.id = len(self.docs)
            doc.content = rf.content
            doc.filename = rf.filename
            for token in tokens:
                doc.termCount[token] = doc.termCount.get(token, 0) + 1
                doc.tokenCount += 1
            self.docs.append(doc)

        if not self.docs:
            raise RuntimeError("\n\n\n[Error] Khong tim thay file hop le!!!!\n\n\n")

        self.df = computeDF(self.docs)
        self.idf = computeIDF(self.df, len(self.docs))
        computeTFIDFAndNorm(self.docs, self.idf)

        for doc in self.docs:
            for word, count in doc.termCount.items():
                if word not in self.postings:
                    self.postings[word] = []
                self.postings[word].append(doc.id)

        self.isBuilt = True

    def vectorizeQuery(self, rawQuery: str) -> QueryVector:
        """Chuyen doi cau truy van tho thanh vector TF-IDF dua tren tu vung hien co.

        Cac tu khong nam trong tu dien `idf` se duoc ghi nhan vao `unknownWords`
        va khong lam thay doi tu vung cua tap tai lieu.

        Args:
            rawQuery: Chuoi truy van goc nguoi dung nhap vao.

        Returns:
            Doi tuong `QueryVector` chua trong so, chuan L2, danh sach tu la
            va co danh dau truy van rong sau tien xu ly.
        """
        qVec = QueryVector()
        tokens = preprocess(rawQuery, self.stopWords)
        if not tokens:
            qVec.isEmptyAfterPreprocess = True
            return qVec

        qTermCount: dict[str, int] = {}
        knownTokenCount = 0

        for token in tokens:
            if token in self.idf:
                qTermCount[token] = qTermCount.get(token, 0) + 1
                knownTokenCount += 1
            else:
                if token not in qVec.unknownWords:
                    qVec.unknownWords.append(token)

        if knownTokenCount == 0:
            return qVec

        sumSquares = 0.0
        for word, count in qTermCount.items():
            tfval = float(count) / knownTokenCount
            tfidfval = self.idf[word] * tfval
            qVec.weights[word] = tfidfval
            sumSquares += tfidfval * tfidfval

        qVec.norm = math.sqrt(sumSquares)
        return qVec

    @staticmethod
    def computeCosine(
        queryWeights: dict[str, float],
        queryNorm: float,
        docWeights: dict[str, float],
        docNorm: float
    ) -> float:
        """Tinh do tuong dong Cosine giua vector truy van va vector tai lieu.

        Args:
            queryWeights: Tu dien trong so TF-IDF cua truy van.
            queryNorm: Chuan L2 cua vector truy van.
            docWeights: Tu dien trong so TF-IDF cua tai lieu.
            docNorm: Chuan L2 cua vector tai lieu.

        Returns:
            Gia tri Cosine Similarity trong doan `[0.0, 1.0]`, hoac `0.0` neu
            mot trong hai chuan nho hon hoac bang `0.0`.
        """
        if queryNorm <= 0.0 or docNorm <= 0.0:
            return 0.0

        dot = 0.0
        for word, qWeight in queryWeights.items():
            if word in docWeights:
                dot += docWeights[word] * qWeight
        return dot / (queryNorm * docNorm)

    def searchBaseline(self, rawQuery: str, k: int = 5, withSnippet: bool = True) -> SearchResponse:
        """Tim kiem Top K tai lieu bang cach duyet tuyen tinh toan bo tap tai lieu.

        Sap xep ket qua giam dan theo `score`, neu bang diem thi tang dan theo `documentId`.

        Args:
            rawQuery: Cau truy van goc.
            k: So luong ket qua toi da can tra ve.
            withSnippet: Neu `True`, sinh doan trich ngu canh cho tung ket qua Top K.

        Returns:
            Doi tuong `SearchResponse` chua danh sach ket qua, so ung vien,
            tong so tai lieu khop va thoi gian thuc thi (ms).

        Raises:
            RuntimeError: Neu goi tim kiem truoc khi goi `build`.
        """
        if not self.isBuilt:
            raise RuntimeError("\n\n\n[Error] Search engine chua duoc build!!!!\n\n\n")
        response = SearchResponse()
        startTime = time.perf_counter()

        if k <= 0:
            return response

        response.queryVec = self.vectorizeQuery(rawQuery)
        if response.queryVec.isEmptyAfterPreprocess or response.queryVec.norm <= 0.0:
            endTime = time.perf_counter()
            response.elapsedMs = (endTime - startTime) * 1000.0
            return response

        response.candidateCount = len(self.docs)
        allResults: list[SearchResult] = []
        for doc in self.docs:
            score = SearchEngine.computeCosine(
                response.queryVec.weights, response.queryVec.norm,
                doc.weights, doc.norm
            )
            if math.isfinite(score) and score > 0.0:
                allResults.append(SearchResult(doc.id, score, ""))

        response.totalMatched = len(allResults)
        allResults.sort(key=lambda item: (-item.score, item.documentId))

        if len(allResults) > k:
            allResults = allResults[:k]

        if withSnippet:
            for item in allResults:
                item.snippet = SearchEngine.generateSnippet(
                    self.docs[item.documentId].content,
                    response.queryVec.weights
                )

        response.results = allResults
        endTime = time.perf_counter()
        response.elapsedMs = (endTime - startTime) * 1000.0
        return response

    @staticmethod
    def generateSnippet(
        content: str,
        queryWeights: dict[str, float],
        windowRadius: int = 60
    ) -> str:
        """Trich xuat doan van ban ngan xung quanh tu khoa truy van co trong so cao nhat.

        Tu dong can chinh bien trai/phai theo ranh gioi tu de tranh cat ngang chu.
        Neu khong tim thay tu khoa khop, trich phan dau tai lieu kem tien to
        `[Trich tai lieu] `.

        Args:
            content: Toan bo noi dung goc cua tai lieu.
            queryWeights: Tu dien trong so cac tu khoa trong truy van.
            windowRadius: So ky tu mo rong ve moi phia quanh tu khoa trung tam.

        Returns:
            Chuoi doan trich mot dong da lam phang khoang trang.
        """
        if not content:
            return ""
        spans: list[TokenSpan] = tokenizeWithSpans(content)
        matchStart = -1
        matchEnd = 0
        bestWeight = -1000000000.0
        for sp in spans:
            if sp.text in queryWeights and bestWeight < queryWeights[sp.text]:
                bestWeight = queryWeights[sp.text]
                matchStart = sp.start
                matchEnd = sp.start + sp.length

        if matchStart == -1:
            length = min(len(content), windowRadius * 2)
            head = flattenWhiteSpace(content[:length])
            if length < len(content):
                head += "..."
            return "[Trich tai lieu] " + head

        winStart = matchStart - windowRadius if matchStart > windowRadius else 0
        winEnd = min(len(content), matchEnd + windowRadius)
        if winStart > 0 and not isAsciiSpace(content[winStart - 1]):
            while winStart < matchStart and not isAsciiSpace(content[winStart]):
                winStart += 1
            while winStart < matchStart and isAsciiSpace(content[winStart]):
                winStart += 1
        if winEnd < len(content) and not isAsciiSpace(content[winEnd]):
            while winEnd > matchEnd and not isAsciiSpace(content[winEnd - 1]):
                winEnd -= 1
            while winEnd > matchEnd and isAsciiSpace(content[winEnd - 1]):
                winEnd -= 1

        snippet = flattenWhiteSpace(content[winStart:winEnd])
        if winStart > 0:
            snippet = "..." + snippet
        if winEnd < len(content):
            snippet += "..."
        return snippet

    def searchIndexed(self, rawQuery: str, k: int = 5, withSnippet: bool = True) -> SearchResponse:
        """Tim kiem Top K tai lieu thong qua chi muc dao (Inverted Index).

        Chi tinh Cosine Similarity tren tap ung vien lay tu danh sach `postings`
        cua cac tu khoa trong truy van, dam bao ket qua khop hoan toan voi `searchBaseline`.

        Args:
            rawQuery: Cau truy van goc.
            k: So luong ket qua toi da can tra ve.
            withSnippet: Neu `True`, sinh doan trich ngu canh cho tung ket qua Top K.

        Returns:
            Doi tuong `SearchResponse` chua danh sach ket qua, so ung vien,
            so luot duyet posting (`postingOps`) va thoi gian thuc thi (ms).

        Raises:
            RuntimeError: Neu goi tim kiem truoc khi goi `build`.
        """
        if not self.isBuilt:
            raise RuntimeError("\n\n\n[Error] Search engine chua duoc build!!!!\n\n\n")
        startTime = time.perf_counter()
        response = SearchResponse()

        if k <= 0:
            return response

        response.queryVec = self.vectorizeQuery(rawQuery)
        if len(response.queryVec.weights) == 0 or response.queryVec.norm <= 0.0:
            endTime = time.perf_counter()
            response.elapsedMs = (endTime - startTime) * 1000.0
            return response

        candidateId: set[int] = set()
        for word, weight in response.queryVec.weights.items():
            if word in self.postings:
                postingList = self.postings[word]
                response.postingOps += len(postingList)
                for docId in postingList:
                    candidateId.add(docId)

        response.candidateCount = len(candidateId)
        allResults: list[SearchResult] = []
        for docId in candidateId:
            score = SearchEngine.computeCosine(
                response.queryVec.weights, response.queryVec.norm,
                self.docs[docId].weights, self.docs[docId].norm
            )
            if score > 0.0 and math.isfinite(score):
                allResults.append(SearchResult(docId, score, ""))

        response.totalMatched = len(allResults)
        allResults.sort(key=lambda item: (-item.score, item.documentId))

        if len(allResults) > k:
            allResults = allResults[:k]

        if withSnippet:
            for item in allResults:
                item.snippet = SearchEngine.generateSnippet(
                    self.docs[item.documentId].content,
                    response.queryVec.weights
                )

        response.results = allResults
        endTime = time.perf_counter()
        response.elapsedMs = (endTime - startTime) * 1000.0
        return response