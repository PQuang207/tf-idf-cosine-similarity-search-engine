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
    return c.isascii() and c.isspace()


def flattenWhiteSpace(raw: str) -> str:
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
        self.isBuilt: bool = False
        self.skippedFilesCount: int = 0
        self.stopWords: set[str] = set()
        self.docs: list[Document] = []
        self.df: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[int]] = {}

    def getDocument(self) -> list[Document]:
        return self.docs

    def getDF(self) -> dict[str, int]:
        return self.df

    def getIDF(self) -> dict[str, float]:
        return self.idf

    def getStopWords(self) -> set[str]:
        return self.stopWords

    def getPostings(self) -> dict[str, list[int]]:
        return self.postings

    def getSkippedFilesCount(self) -> int:
        return self.skippedFilesCount

    def build(self, folderPath: str, stopWordsPath: str) -> None:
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
        if queryNorm <= 0.0 or docNorm <= 0.0:
            return 0.0

        dot = 0.0
        for word, qWeight in queryWeights.items():
            if word in docWeights:
                dot += docWeights[word] * qWeight
        return dot / (queryNorm * docNorm)

    def searchBaseline(self, rawQuery: str, k: int = 5, withSnippet: bool = True) -> SearchResponse:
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