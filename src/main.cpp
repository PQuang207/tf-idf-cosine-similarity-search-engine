#include "../include/document.h"
#include "../include/tokenizer.h"
#include "../include/tfidf.h"
#include "../include/search_engine.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace std;

namespace fs = filesystem;

struct EvalItem
{
    string query;
    unordered_set<string> relevantFiles;
};

bool isClose(double actual, double expected, double eps = 1e-6);
double computeMedian(vector<double>& values);
string resolvePath(const string& relativePath);
string trimStr(const string& s);
vector<EvalItem> loadEvalQueries(const string& evalFilePath);
void printSearchResponse(
    const SearchEngine& engine, 
    const string& query, 
    int k, 
    bool compareWithBaseline
);
void Check(const SearchEngine& engine, const string& query, int k);
void runAllTests(const string& toyFolder, const string& stopWordsPath);
void runEvaluationAndBenchMark(
    const SearchEngine& engine,
    const string& evalFilePath,
    int k = 5,
    int benchRuns = 200
);

int main()
{
    string toyPath = resolvePath("data/toy");
    string stopWordsPath = resolvePath("stopWords.txt");

    runAllTests(toyPath, stopWordsPath);
    SearchEngine engine;
    auto startTime = chrono::steady_clock::now();
    engine.build(toyPath, stopWordsPath);
    auto endTime = chrono::steady_clock::now();
    double buildMs = chrono::duration<double, milli>(endTime - startTime).count();
    cout << "================= MINI SEARCH ENGINE =================\n";
    cout << "Thu muc chua du lieu: " << toyPath << "\n";
    cout << "So tai lieu hop le: " << engine.getDocument().size() << "| Loai: " << engine.getSkippedFilesCount() << "\n";
    cout << "Kich thuoc tu vung: " << engine.getDF().size() << "\n";
    cout << fixed << setprecision(4) << "Thoi gian build: " << buildMs << " ms\n";
    cout << "------------------------------------------------------\n";
    cout << "Lenh: \n";
    cout << "  Nhap cau truy van bat ky va nhan Enter de tim kiem.\n";
    cout << "  '/k <so>' de doi so luong ket qua Top K(default k = 5)\n";
    cout << "  '/compare' de bat/tat doi chieu truc tiep voi Baseline\n";
    cout << "  '/exit' de tat chuong trinh\n";
    cout << "  '/load data/demo' de nap bo du lieu moi\n";
    cout << "  '/eval' de chay Precision@5 va Benchmark\n";
    cout << "  '/exit' de thoat chuong trinh\n";
    cout << "======================================================\n";

    int currentK = 5;
    bool compareMode = true;
    string input;
    while (1)
    {
        cout << "k = " << currentK << "\n";
        cout << "Compare mode : " << ((compareMode) ? "ON" : "OFF" )<< "\n";
        cout << "Nhap input: \n";
        if (!getline(cin, input))
            break;
        if (input == "/exit")
            break;
        if (input == "/compare")
        {
            compareMode = !compareMode;
            continue;
        }
        if (input.rfind("/k", 0) == 0 || input == "/k")
        {
            istringstream iss(input.substr(2));
            int newK = 0;
            string extra;
            if (iss >> newK && !(iss >> extra) && newK > 0)
            {
                currentK = newK;
                cout << "Cap nhat top k = " << newK << " thanh cong!!!\n";
            }
            else
                cout << "Cu phap khong hop le!!!\n";
            continue;
        }
        if (input.rfind("/load ", 0) == 0)
        {
            string newFolder = resolvePath(trimStr(input.substr(6)));
            auto tb0 = chrono::steady_clock::now();
            engine.build(newFolder, stopWordsPath);
            auto tb1 = chrono::steady_clock::now();
            double ms = chrono::duration<double, milli>(tb1 - tb0).count();
            cout << "Da nap thu muc " << newFolder << "| N = " << engine.getDocument().size()
                 << "| Bo qua : " << engine.getSkippedFilesCount()
                 << "| V = " << engine.getDF().size()
                 << "| Build: " << fixed << setprecision(3) << ms << "ms\n";
            continue;
        }
        if (input == "/eval")
        {
            runEvaluationAndBenchMark(engine, resolvePath("eval/eval_queries.txt"), 5, 200);
            continue;
        }
        printSearchResponse(engine, input, currentK, compareMode);
    }
    return 0;
}

string resolvePath(const string& relativePath)
{
    if (filesystem::exists(relativePath))
        return relativePath;
    return "../" + relativePath;
}

bool isClose(double actual, double expected, double eps)
{
    return abs(actual - expected) < eps;
}

void printSearchResponse(
    const SearchEngine& engine, 
    const string& query, 
    int k, 
    bool compareWithBaseline
)
{
    cout << "--------------------------------------------------------------------------\n";
    cout << "Query: \"" << query << "\" (Top K = " << k << ")\n";
    if (k <= 0)
    {
        cout << "\n[N] K phai la so nguyen duong\n";
        return;
    }

    SearchResponse res = engine.searchIndexed(query, k);

    if (!res.queryVec.unknownWords.empty())
    {
        cout << "\n[W] Bo qua cac tu :\n";
        for (const string& word: res.queryVec.unknownWords)
            cout << "'" << word << "' ";
        cout << "\n";
    }
    if (res.queryVec.isEmptyAfterPreprocess)
    {
        cout << "\n[R] Query rong, chi chua toan cac stop words!!!\n";
        return;
    }
    if (res.queryVec.weights.empty())
    {
        cout << "\n[R] Khong co tu khoa trong bo du lieu!!!\n";
        return;
    }
    if (res.results.empty())
    {
        cout << "\n[R] Khong tim thay tai lieu phu hop!!!\n";
        return;
    }
    const vector<Document>& docs = engine.getDocument();
    cout << "\nTim thay tong cong " << res.totalMatched << "!!!";
    cout << "\nUng vien: " << res.candidateCount << "/" << docs.size();
    cout << "\n[Time][" << res.elapsedMs << "]"; 
    cout << "\nTop " << k << ": \n";
    cout << fixed << setprecision(6);
    for (size_t i = 0; i < res.results.size(); i++)
    {
        int docId = res.results[i].documentId;
        double score = res.results[i].score;
        cout << " #" << i + 1 << " | ID: " << docId << " | File name: " << docs[docId].filename 
             << "| Score: " << score << "\n";
        cout << "Snippet: " << res.results[i].snippet << "\n\n";
    }
    if (compareWithBaseline)
    {
        SearchResponse base = engine.searchBaseline(query, k);
        bool sameResults = (base.totalMatched == res.totalMatched && base.results.size() == res.results.size());
        for (size_t i = 0; sameResults && i < base.results.size(); i++)
            if (base.results[i].documentId != res.results[i].documentId || 
                !isClose(base.results[i].score, res.results[i].score)           
            )
                sameResults = false;
        cout << "\n[Doi chieu voi Baseline]Ung vien: " << base.candidateCount << "/" << docs.size();
        cout << "\n[Time][" << base.elapsedMs << "]"; 
        cout << "\nKhop ket qua: " << (sameResults ? "YES" : "NO") << "\n";
    }
    cout << "\n";
}

void Check(const SearchEngine& engine, const string& query, int k)
{
    SearchResponse base = engine.searchBaseline(query, k);
    SearchResponse idx = engine.searchIndexed(query, k);

    assert(base.totalMatched == idx.totalMatched);
    assert(base.results.size() == idx.results.size());
    for (size_t i = 0; i < base.results.size(); i++)
    {
        assert(base.results[i].documentId == idx.results[i].documentId);
        assert(isClose(base.results[i].score, idx.results[i].score, 1e-9));
        // cout << i << "  " << base.results[i].snippet << "  " << idx.results[i].snippet << "\n";
        assert(base.results[i].snippet == idx.results[i].snippet);
    }
}

void runAllTests(const std::string& toyFolder, const std::string& stopWordsPath) 
{
    cout << "=== CHAY BO KIEM THU TOAN DIEN ===\n";
    auto stopWords = loadStopWords(stopWordsPath);
    assert((tokenize("Hello, MACHINE Learning!!!") == vector<string>{"hello", "machine", "learning"}));
    assert((tokenize("C++ and C# and F#") == vector<string>{"c++", "and", "c#", "and", "f#"}));
    assert((tokenize("data-base") == vector<string>{"data", "base"}));
    assert(tokenize("   \n\t  ").empty());
    assert(preprocess("machine learning is a branch of artificial intelligence", stopWords).size() == 5);
    assert(preprocess("is a of", stopWords).empty());

    SearchEngine engine;
    engine.build(toyFolder, stopWordsPath);
    engine.build(toyFolder, stopWordsPath);
    const auto& docs = engine.getDocument();
    const auto& df = engine.getDF();
    const auto& idf = engine.getIDF();
    const auto& postings = engine.getPostings();

    assert(docs.size() == 3);
    assert(df.at("machine") == 2);
    assert(isClose(idf.at("machine"), 1.287682072));
    assert(isClose(docs[0].norm, 1.027362));
    assert((postings.at("machine") == vector<int>{0, 1}));
    assert((postings.at("learning") == vector<int>{0}));
    double selfSim = SearchEngine::computeCosine(docs[0].weights, docs[0].norm, docs[0].weights, docs[0].norm);
    assert(isClose(selfSim, 1.0, 1e-9));
    double zeroSim = SearchEngine::computeCosine(docs[0].weights, docs[0].norm, docs[2].weights, docs[2].norm);
    assert(isClose(zeroSim, 0.0, 1e-9));

    unordered_map<string, double> doubledWeights;
    for (const auto& [w, val] : docs[0].weights) doubledWeights[w] = val * 2.0;
    QueryVector qv = engine.vectorizeQuery("machine learning");
    double simOrig = SearchEngine::computeCosine(qv.weights, qv.norm, docs[0].weights, docs[0].norm);
    double simDoubled = SearchEngine::computeCosine(qv.weights, qv.norm, doubledWeights, docs[0].norm * 2.0);
    assert(isClose(simOrig, simDoubled, 1e-9));

    vector<string> testQueries = {
        "machine learning", "machine", "python code",
        "machine unknownword", "unknownword", "is a the", "   "
    };
    for (const auto& q : testQueries) {
        Check(engine, q, 5);
        Check(engine, q, 1);
        Check(engine, q, 0);
        Check(engine, q, 100);
    }
    SearchResponse idxRes = engine.searchIndexed("machine learning", 5);
    assert(idxRes.candidateCount == 2);
    assert(idxRes.results.size() == 2);
    assert(idxRes.results[0].documentId == 0 && isClose(idxRes.results[0].score, 0.943085997));
    assert(idxRes.results[1].documentId == 1 && isClose(idxRes.results[1].score, 0.366446816));
    size_t vocabBefore = idf.size();
    engine.searchIndexed("totally_brand_new_word_xyz", 5);
    assert(engine.getDocument().size() == 3);
    assert(engine.getIDF().size() == vocabBefore);
    assert(engine.getDF().size() == vocabBefore);
    unordered_map<string, double> qNet = {{"net", 1.0}};
    string sn1 = SearchEngine::generateSnippet("The internet connects every global computer to a local Net!", qNet, 10);
    assert(sn1.find("Net!") != string::npos); // Giữ đúng chữ hoa gốc và khớp đúng token "Net"
    assert(sn1.find("internet") == string::npos); // Không khớp nhầm ở đầu câu

    unordered_map<string, double> qMachine = {{"machine", 1.0}};
    string sn2 = SearchEngine::generateSnippet("Machine", qMachine, 60);
    assert(sn2 == "Machine"); // Từ nằm sát cả đầu lẫn cuối file không bị out_of_range
    fs::path tmpDir = fs::path(toyFolder).parent_path() / "_tmp_test_phase4";
    fs::remove_all(tmpDir);
    fs::create_directories(tmpDir);
    {
        ofstream f(tmpDir / "only_stop.txt");
        f << "the is a an of";
    }
    bool threwEmptyCorpus = false;
    try 
    {
        SearchEngine emptyEngine;
        emptyEngine.build(tmpDir.string(), stopWordsPath);
    } 
    catch (const runtime_error&) 
    {
        threwEmptyCorpus = true;
    }
    assert(threwEmptyCorpus);
    {
        ofstream fa(tmpDir / "a_first.txt");
        fa << "Machine learning algorithms";
        ofstream fb(tmpDir / "b_second.txt");
        fb << "Machine learning algorithms";
    }
    SearchEngine tieEngine;
    tieEngine.build(tmpDir.string(), stopWordsPath);
    Check(tieEngine, "machine learning", 5);
    SearchResponse tieRes = tieEngine.searchIndexed("machine learning", 5);
    assert(tieRes.results.size() == 2);
    assert(isClose(tieRes.results[0].score, tieRes.results[1].score, 1e-9));
    assert(tieRes.results[0].documentId == 0); // a_first.txt
    assert(tieRes.results[1].documentId == 1); // b_second.txt
    fs::remove_all(tmpDir);

    cout << "[PASS] Tat ca cac bai kiem thu Chang 1-4 (Tokenize, TF-IDF, Baseline==Indexed, Snippet, Tie, Edge cases) deu dat 100%!\n\n";
}

string trimStr(const string& s)
{
    size_t start = 0;
    while (start < s.size() && isspace(static_cast<int>(s[start]))) start++;
    size_t end = s.size();
    while (end > start && isspace(static_cast<int>(s[end - 1]))) end--;
    return s.substr(start, end - start);
}

vector<EvalItem> loadEvalQueries(const string& evalFilePath)
{
    ifstream in(evalFilePath);
    if (!in.is_open())
        throw::runtime_error("[Error] Khong mo duoc file eval: " + evalFilePath);
    vector<EvalItem> items;
    string line;
    while (getline(in, line))
    {
        line = trimStr(line);
        if (line.empty() || line[0] == '#')
            continue;
        
        size_t barPos = line.find('|');
        if (barPos == string::npos)
            continue;
        
        EvalItem item;
        item.query = line.substr(0, barPos);
        string filePart = line.substr(barPos + 1);
        stringstream is(filePart);
        string filename;
        while (getline(is, filename, ','))
        {
            filename = trimStr(filename);
            if (!filename.empty())
                item.relevantFiles.insert(filename);
        }
        if (!item.query.empty())
            items.push_back(item);
    }
    return items;
}

double computeMedian(vector<double>& values)
{
    if (values.empty())
        return 0;
    sort(values.begin(), values.end());
    size_t n = values.size();
    if (n % 2 == 1)
        return values[n / 2];
    return (values[n / 2] + values[(n - 1) / 2]) / 2;
}

void runEvaluationAndBenchMark(
    const SearchEngine& engine,
    const string& evalFilePath,
    int k,
    int benchRuns
)
{
    auto items = loadEvalQueries(evalFilePath);
    if (items.empty())
    {
        cout << "\n\n\n[Thong bao] Khong co cau query hop le!!!";
        return;
    }
    const auto& docs = engine.getDocument();
    size_t N = docs.size();
    size_t V = engine.getDF().size();
    cout << "==== PRECISION@" << k << ", N = " << N << ", V = " << V << " ====\n";
    double sumPrecision = 0;
    for (size_t idx = 0; idx < items.size(); idx++)
    {
        const auto& item = items[idx];
        SearchResponse res = engine.searchIndexed(item.query, k, false);

        int hits = 0;
        cout << "Query " << idx + 1 << ": \"" << item.query << "\"\n";
        cout << "\tTop k: ";
        if (res.results.empty())
            cout << "(Khong co ket qua)!!!";
        else
        {
            for (size_t i = 0; i < res.results.size(); i++)
            {
                const string& filename = docs[res.results[i].documentId].filename;
                bool isRelevant = (item.relevantFiles.find(filename) != item.relevantFiles.end());
                if (isRelevant)
                    hits++;
                cout << (i > 0 ? ", " : "") << filename << (isRelevant ? " [Relevant]" : " [X]") << "\n";
            }
            double pr = static_cast<double>(hits) / k;
            sumPrecision += pr;
            cout << "\n Tai lieu lien quan: " << hits << " / " << k;
            cout << "\n Precision@" << k << " = " << fixed << setprecision(2) << pr << "\n\n";
        }
    }
    cout << "--- Trung binh Precision@" << k << " tren " << items.size() << " query = "
         << fixed << setprecision(4) << (sumPrecision / items.size()) << " ---\n";
    cout << "==== BENCHMARK (K = "<< k << ", Lap = " << benchRuns << " lan/query, Lay median, khong tinh snippet) ====\n";
    cout << left << setw(28) << "Query" << " | " << setw(7) << "C/N" << " | " << setw(5) << "P" << " | " << setw(13) << "Base med(ms)" << " | " << setw(13) << "Idx med(ms)" << " | " << "Match\n";
    cout << "------------------------------------------------------------------\n";
    for (const auto& item : items)
    {
        vector<double> baseTimes;
        vector<double> idxTimes;
        baseTimes.reserve(benchRuns);
        idxTimes.reserve(benchRuns);
        SearchResponse lastBase, lastIdx;
        for (int r = 0; r < benchRuns; r++)
        {
            lastBase = engine.searchBaseline(item.query, k, false);
            baseTimes.push_back(lastBase.elapsedMs);

            lastIdx = engine.searchIndexed(item.query, k, false);
            idxTimes.push_back(lastIdx.elapsedMs);
        }
        bool exactMatch = (lastBase.totalMatched == lastIdx.totalMatched &&
                           lastBase.results.size() == lastIdx.results.size());
        for (size_t i = 0; exactMatch && i < lastBase.results.size(); ++i) 
        {
            if (lastBase.results[i].documentId != lastIdx.results[i].documentId ||
                !isClose(lastBase.results[i].score, lastIdx.results[i].score, 1e-9)) 
                exactMatch = false;
        }
        double baseMed = computeMedian(baseTimes);
        double idxMed = computeMedian(idxTimes);

        string shortQ = item.query.size() > 26 ? item.query.substr(0, 23) + "..." : item.query;
        string cnStr = to_string(lastIdx.candidateCount) + "/" + to_string(N);
        cout << left << setw(28) << shortQ << " | " << setw(7) << cnStr
             << " | " << setw(5) << lastIdx.postingOps
             << " | " << fixed << setprecision(5) << setw(13) << baseMed
             << " | " << setw(13) << idxMed
             << " | " << (exactMatch ? "YES" : "NO") << "\n";
    }
}
