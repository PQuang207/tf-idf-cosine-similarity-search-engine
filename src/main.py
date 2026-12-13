from dataclasses import dataclass, field
from pathlib import Path
import shutil
import time

from document import Document
from tokenizer import loadStopWords, tokenize, preprocess
from tfidf import computeDF, computeIDF, computeTFIDFAndNorm
from search_engine import SearchEngine, QueryVector, SearchResult, SearchResponse


@dataclass
class EvalItem:
    query: str = ""
    relevantFiles: set[str] = field(default_factory=set)


def main() -> None:
    toyPath = resolvePath("data/toy")
    stopWordsPath = resolvePath("stopwords.txt")

    engine = SearchEngine()
    startTime = time.perf_counter()
    engine.build(toyPath, stopWordsPath)
    endTime = time.perf_counter()
    buildMs = (endTime - startTime) * 1000.0
    print("================= MINI SEARCH ENGINE =================")
    print(f"Thu muc chua du lieu: {toyPath}")
    print(f"So tai lieu hop le: {len(engine.getDocument())}| Loai: {engine.getSkippedFilesCount()}")
    print(f"Kich thuoc tu vung: {len(engine.getDF())}")
    print(f"Thoi gian build: {buildMs:.4f} ms")
    print("------------------------------------------------------")
    print("Lenh: ")
    print("  Nhap cau truy van bat ky va nhan Enter de tim kiem.")
    print("  '/k <so>' de doi so luong ket qua Top K(default k = 5)")
    print("  '/compare' de bat/tat doi chieu truc tiep voi Baseline")
    print("  '/exit' de tat chuong trinh")
    print("  '/load data/demo' de nap bo du lieu moi")
    print("  '/eval' de chay Precision@5 va Benchmark")
    print("  '/test' de chay bo kiem thu")
    print("  '/exit' de thoat chuong trinh")
    print("======================================================")

    currentK = 5
    compareMode = True
    while True:
        print(f"k = {currentK}")
        print(f"Compare mode : {'ON' if compareMode else 'OFF'}")
        print("Nhap input: ")
        try:
            userInput = input()
        except EOFError:
            break
        if userInput == "/exit":
            break
        if userInput == "/compare":
            compareMode = not compareMode
            continue
        if userInput.startswith("/k"):
            parts = userInput[2:].split()
            if len(parts) == 1:
                try:
                    newK = int(parts[0])
                    if newK > 0:
                        currentK = newK
                        print(f"Cap nhat top k = {newK} thanh cong!!!")
                    else:
                        print("Cu phap khong hop le!!!")
                except ValueError:
                    print("Cu phap khong hop le!!!")
            else:
                print("Cu phap khong hop le!!!")
            continue
        if userInput.startswith("/load "):
            newFolder = resolvePath(trimStr(userInput[6:]))
            tb0 = time.perf_counter()
            engine.build(newFolder, stopWordsPath)
            tb1 = time.perf_counter()
            ms = (tb1 - tb0) * 1000.0
            print(
                f"Da nap thu muc {newFolder}| N = {len(engine.getDocument())}"
                f"| Bo qua : {engine.getSkippedFilesCount()}"
                f"| V = {len(engine.getDF())}"
                f"| Build: {ms:.3f}ms"
            )
            continue
        if userInput == "/eval":
            runEvaluationAndBenchMark(engine, resolvePath("eval/eval_queries.txt"), 5, 200)
            continue
        if userInput == "/test":
            runAllTests(toyPath, stopWordsPath)
            continue
        printSearchResponse(engine, userInput, currentK, compareMode)


def resolvePath(relativePath: str) -> str:
    if Path(relativePath).exists():
        return relativePath
    return "../" + relativePath


def isClose(actual: float, expected: float, eps: float = 1e-6) -> bool:
    return abs(actual - expected) < eps


def printSearchResponse(
    engine: SearchEngine,
    query: str,
    k: int,
    compareWithBaseline: bool
) -> None:
    print("--------------------------------------------------------------------------")
    print(f'Query: "{query}" (Top K = {k})')
    if k <= 0:
        print("\n[N] K phai la so nguyen duong")
        return

    res = engine.searchIndexed(query, k)

    if res.queryVec.unknownWords:
        print("\n[W] Bo qua cac tu :")
        print("".join(f"'{word}' " for word in res.queryVec.unknownWords))
    if res.queryVec.isEmptyAfterPreprocess:
        print("\n[R] Query rong, chi chua toan cac stop words!!!")
        return
    if not res.queryVec.weights:
        print("\n[R] Khong co tu khoa trong bo du lieu!!!")
        return
    if not res.results:
        print("\n[R] Khong tim thay tai lieu phu hop!!!")
        return

    docs = engine.getDocument()
    print(f"\nTim thay tong cong {res.totalMatched}!!!", end="")
    print(f"\nUng vien: {res.candidateCount}/{len(docs)}", end="")
    print(f"\n[Time][{res.elapsedMs:.4f}]", end="")
    print(f"\nTop {k}: ")
    for i, item in enumerate(res.results):
        docId = item.documentId
        score = item.score
        print(f" #{i + 1} | ID: {docId} | File name: {docs[docId].filename}| Score: {score:.6f}")
        print(f"Snippet: {item.snippet}\n")

    if compareWithBaseline:
        base = engine.searchBaseline(query, k)
        sameResults = (base.totalMatched == res.totalMatched and len(base.results) == len(res.results))
        for i in range(len(base.results)):
            if not sameResults:
                break
            if (base.results[i].documentId != res.results[i].documentId or
                    not isClose(base.results[i].score, res.results[i].score)):
                sameResults = False
        print(f"\n[Doi chieu voi Baseline]Ung vien: {base.candidateCount}/{len(docs)}", end="")
        print(f"\n[Time][{base.elapsedMs:.6f}]", end="")
        print(f"\nKhop ket qua: {'YES' if sameResults else 'NO'}")
    print()


def Check(engine: SearchEngine, query: str, k: int) -> None:
    base = engine.searchBaseline(query, k)
    idx = engine.searchIndexed(query, k)

    assert base.totalMatched == idx.totalMatched
    assert len(base.results) == len(idx.results)
    for i in range(len(base.results)):
        assert base.results[i].documentId == idx.results[i].documentId
        assert isClose(base.results[i].score, idx.results[i].score, 1e-9)
        assert base.results[i].snippet == idx.results[i].snippet


def runAllTests(toyFolder: str, stopWordsPath: str) -> None:
    print("=== CHAY BO KIEM THU TOAN DIEN ===")
    stopWords = loadStopWords(stopWordsPath)
    assert tokenize("Hello, MACHINE Learning!!!") == ["hello", "machine", "learning"]
    assert tokenize("C++ and C# and F#") == ["c++", "and", "c#", "and", "f#"]
    assert tokenize("data-base") == ["data", "base"]
    assert len(tokenize("   \n\t  ")) == 0
    assert len(preprocess("machine learning is a branch of artificial intelligence", stopWords)) == 5
    assert len(preprocess("is a of", stopWords)) == 0

    engine = SearchEngine()
    engine.build(toyFolder, stopWordsPath)
    engine.build(toyFolder, stopWordsPath)
    docs = engine.getDocument()
    df = engine.getDF()
    idf = engine.getIDF()
    postings = engine.getPostings()

    assert len(docs) == 3
    assert df["machine"] == 2
    assert isClose(idf["machine"], 1.287682072)
    assert isClose(docs[0].norm, 1.027362)
    assert postings["machine"] == [0, 1]
    assert postings["learning"] == [0]

    selfSim = SearchEngine.computeCosine(docs[0].weights, docs[0].norm, docs[0].weights, docs[0].norm)
    assert isClose(selfSim, 1.0, 1e-9)
    zeroSim = SearchEngine.computeCosine(docs[0].weights, docs[0].norm, docs[2].weights, docs[2].norm)
    assert isClose(zeroSim, 0.0, 1e-9)

    doubledWeights: dict[str, float] = {}
    for w, val in docs[0].weights.items():
        doubledWeights[w] = val * 2.0
    qv = engine.vectorizeQuery("machine learning")
    simOrig = SearchEngine.computeCosine(qv.weights, qv.norm, docs[0].weights, docs[0].norm)
    simDoubled = SearchEngine.computeCosine(qv.weights, qv.norm, doubledWeights, docs[0].norm * 2.0)
    assert isClose(simOrig, simDoubled, 1e-9)

    testQueries = [
        "machine learning", "machine", "python code",
        "machine unknownword", "unknownword", "is a the", "   "
    ]
    for q in testQueries:
        Check(engine, q, 5)
        Check(engine, q, 1)
        Check(engine, q, 0)
        Check(engine, q, 100)

    idxRes = engine.searchIndexed("machine learning", 5)
    assert idxRes.candidateCount == 2
    assert len(idxRes.results) == 2
    assert idxRes.results[0].documentId == 0 and isClose(idxRes.results[0].score, 0.943085997)
    assert idxRes.results[1].documentId == 1 and isClose(idxRes.results[1].score, 0.366446816)

    vocabBefore = len(idf)
    engine.searchIndexed("totally_brand_new_word_xyz", 5)
    assert len(engine.getDocument()) == 3
    assert len(engine.getIDF()) == vocabBefore
    assert len(engine.getDF()) == vocabBefore

    qNet = {"net": 1.0}
    sn1 = SearchEngine.generateSnippet("The internet connects every global computer to a local Net!", qNet, 10)
    assert "Net!" in sn1  # Giu dung chu hoa goc va khop dung token "Net"
    assert "internet" not in sn1  # Khong khop nham o dau cau

    qMachine = {"machine": 1.0}
    sn2 = SearchEngine.generateSnippet("Machine", qMachine, 60)
    assert sn2 == "Machine"  # Tu nam sat ca dau lan cuoi file khong bi out_of_range

    tmpDir = Path(toyFolder).parent / "_tmp_test_phase4"
    shutil.rmtree(tmpDir, ignore_errors=True)
    tmpDir.mkdir(parents=True, exist_ok=True)
    with open(tmpDir / "only_stop.txt", "w", encoding="utf-8") as f:
        f.write("the is a an of")

    threwEmptyCorpus = False
    try:
        emptyEngine = SearchEngine()
        emptyEngine.build(str(tmpDir), stopWordsPath)
    except RuntimeError:
        threwEmptyCorpus = True
    assert threwEmptyCorpus

    with open(tmpDir / "a_first.txt", "w", encoding="utf-8") as fa:
        fa.write("Machine learning algorithms")
    with open(tmpDir / "b_second.txt", "w", encoding="utf-8") as fb:
        fb.write("Machine learning algorithms")

    tieEngine = SearchEngine()
    tieEngine.build(str(tmpDir), stopWordsPath)
    Check(tieEngine, "machine learning", 5)
    tieRes = tieEngine.searchIndexed("machine learning", 5)
    assert len(tieRes.results) == 2
    assert isClose(tieRes.results[0].score, tieRes.results[1].score, 1e-9)
    assert tieRes.results[0].documentId == 0  # a_first.txt
    assert tieRes.results[1].documentId == 1  # b_second.txt
    shutil.rmtree(tmpDir, ignore_errors=True)

    print("[PASS] Tat ca cac bai kiem thu Chang 1-4 (Tokenize, TF-IDF, Baseline==Indexed, Snippet, Tie, Edge cases) deu dat 100%!\n")


def trimStr(s: str) -> str:
    start = 0
    while start < len(s) and s[start].isascii() and s[start].isspace():
        start += 1
    end = len(s)
    while end > start and s[end - 1].isascii() and s[end - 1].isspace():
        end -= 1
    return s[start:end]


def loadEvalQueries(evalFilePath: str) -> list[EvalItem]:
    try:
        inFile = open(evalFilePath, "r", encoding="utf-8")
    except OSError:
        raise RuntimeError(f"[Error] Khong mo duoc file eval: {evalFilePath}")

    items: list[EvalItem] = []
    with inFile:
        for line in inFile:
            line = trimStr(line)
            if not line or line[0] == '#':
                continue

            barPos = line.find('|')
            if barPos == -1:
                continue

            item = EvalItem()
            item.query = trimStr(line[:barPos])
            filePart = line[barPos + 1:]
            for filename in filePart.split(','):
                filename = trimStr(filename)
                if filename:
                    item.relevantFiles.add(filename)
            if item.query:
                items.append(item)
    return items


def computeMedian(values: list[float]) -> float:
    if not values:
        return 0.0
    values.sort()
    n = len(values)
    if n % 2 == 1:
        return values[n // 2]
    return (values[n // 2] + values[(n - 1) // 2]) / 2.0


def runEvaluationAndBenchMark(
    engine: SearchEngine,
    evalFilePath: str,
    k: int = 5,
    benchRuns: int = 200
) -> None:
    items = loadEvalQueries(evalFilePath)
    if not items:
        print("\n\n\n[Thong bao] Khong co cau query hop le!!!", end="")
        return

    docs = engine.getDocument()
    N = len(docs)
    V = len(engine.getDF())
    print(f"==== PRECISION@{k}, N = {N}, V = {V} ====")
    sumPrecision = 0.0
    for idx, item in enumerate(items):
        res = engine.searchIndexed(item.query, k, False)

        hits = 0
        print(f'Query {idx + 1}: "{item.query}"')
        print("\tTop k: ", end="")
        if not res.results:
            print("(Khong co ket qua)!!!")
        else:
            for i, result in enumerate(res.results):
                filename = docs[result.documentId].filename
                isRelevant = filename in item.relevantFiles
                if isRelevant:
                    hits += 1
                prefix = ", " if i > 0 else ""
                tag = " [Relevant]" if isRelevant else " [X]"
                print(f"{prefix}{filename}{tag}")
            pr = float(hits) / k
            sumPrecision += pr
            print(f"\n Tai lieu lien quan: {hits} / {k}", end="")
            print(f"\n Precision@{k} = {pr:.2f}\n")

    print(f"--- Trung binh Precision@{k} tren {len(items)} query = {sumPrecision / len(items):.4f} ---")
    print(f"==== BENCHMARK (K = {k}, Lap = {benchRuns} lan/query, Lay median, khong tinh snippet) ====")
    print(
        f"{'Query':<28} | {'C/N':<7} | {'P':<5} | {'Base med(ms)':<13} | {'Idx med(ms)':<13} | Match"
    )
    print("------------------------------------------------------------------")

    for item in items:
        baseTimes: list[float] = []
        idxTimes: list[float] = []
        lastBase = SearchResponse()
        lastIdx = SearchResponse()
        for r in range(benchRuns):
            lastBase = engine.searchBaseline(item.query, k, False)
            baseTimes.append(lastBase.elapsedMs)

            lastIdx = engine.searchIndexed(item.query, k, False)
            idxTimes.append(lastIdx.elapsedMs)

        exactMatch = (
            lastBase.totalMatched == lastIdx.totalMatched and
            len(lastBase.results) == len(lastIdx.results)
        )
        for i in range(len(lastBase.results)):
            if not exactMatch:
                break
            if (lastBase.results[i].documentId != lastIdx.results[i].documentId or
                    not isClose(lastBase.results[i].score, lastIdx.results[i].score, 1e-9)):
                exactMatch = False

        baseMed = computeMedian(baseTimes)
        idxMed = computeMedian(idxTimes)

        shortQ = item.query[:23] + "..." if len(item.query) > 26 else item.query
        cnStr = f"{lastIdx.candidateCount}/{N}"
        print(
            f"{shortQ:<28} | {cnStr:<7} | {lastIdx.postingOps:<5} | "
            f"{baseMed:<13.5f} | {idxMed:<13.5f} | {'YES' if exactMatch else 'NO'}"
        )


if __name__ == "__main__":
    main()