#include "../include/search_engine.h"
#include "../include/tokenizer.h"
#include "../include/tfidf.h"
#include "../include/document.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <chrono>
#include <iostream>

const vector<Document>& SearchEngine::getDocument() const
{
    return docs;
}

const unordered_map<string, int>& SearchEngine::getDF() const
{
    return df;
}

const unordered_map<string, double>& SearchEngine::getIDF() const
{
    return idf;
}

const unordered_set<string>& SearchEngine::getStopWords() const
{
    return stopWords;
}

const unordered_map<string, vector<int> >& SearchEngine::getPostings() const
{
    return postings;
}

int SearchEngine::getSkippedFilesCount() const
{
    return skippedFilesCount;
}

static string flattenWhiteSpace(const string& raw)
{
    string out;
    out.reserve(raw.size());
    bool prevSpace = false;
    for (char c : raw)
    {
        unsigned char uc = static_cast<unsigned char>(c);
        if (isspace(uc))
        {    
            if (!prevSpace)
            {
                out += ' ';
                prevSpace = true;
            }
        }
        else
        {
            out += c;
            prevSpace = false;
        }
    }
    while (!out.empty() && out.front() == ' ')
        out.erase(out.begin());
    while(!out.empty() && out.back() == ' ')
        out.pop_back();
    return out;
}

void SearchEngine::build(const string& folderPath, const string& stopWordsPath)
{
    skippedFilesCount = 0;
    stopWords.clear();
    docs.clear();
    df.clear();
    idf.clear();
    postings.clear();

    stopWords = loadStopWords(stopWordsPath);
    vector<RawFile> rawFiles = readAllTxtFiles(folderPath);

    for (const auto& rf : rawFiles)
    {
        vector<string> tokens = preprocess(rf.content, stopWords);
        if (tokens.empty())
            {
                skippedFilesCount++;
                continue;
            }
        Document doc;
        doc.id = static_cast<int>(docs.size());
        doc.content = rf.content;
        doc.filename = rf.filename;
        for (const auto& token : tokens)
        {
            doc.termCount[token]++;
            doc.tokenCount++;
        }
        docs.push_back(doc);
    }
    if (docs.empty())
        throw::runtime_error("\n\n\n[Error] Khong tim thay file hop le!!!!\n\n\n");
    
    df = computeDF(docs);
    idf = computeIDF(df, static_cast<int>(docs.size()));
    computeTFIDFAndNorm(docs, idf);

    for (const auto& doc : docs)
    {
        for (const auto& [word, count] : doc.termCount)
            postings[word].push_back(doc.id);
    }

    isBuilt = true;
}

QueryVector SearchEngine::vectorizeQuery(const string& rawQuery) const
{
    QueryVector qVec;
    vector<string> tokens = preprocess(rawQuery, stopWords);
    if (tokens.empty())
    {
        qVec.isEmptyAfterPreprocess = true;
        return qVec;
    }
    unordered_map<string, int> qTermCount;
    int knownTokenCount = 0;

    for (const string& token : tokens)
    {
        if (idf.find(token) != idf.end())
        {
            qTermCount[token]++;
            knownTokenCount++;
        }
        else
        {
            if (find(qVec.unknownWords.begin(), qVec.unknownWords.end(), token) == qVec.unknownWords.end())
                qVec.unknownWords.push_back(token);
        }
    }

    if (knownTokenCount == 0)
        return qVec;
    double sumSquares = 0;
    for (const auto& [word, count] : qTermCount)
    {
        double tfval = static_cast<double>(count) / knownTokenCount;
        double tfidfval = idf.at(word) * tfval;
        qVec.weights[word] = tfidfval;
        sumSquares += tfidfval * tfidfval;
    }
    qVec.norm = sqrt(sumSquares);
    return qVec;
}

double SearchEngine::computeCosine(
    const unordered_map<string, double>& queryWeights,
    double queryNorm,
    const unordered_map<string, double>& docWeights,
    double docNorm
)
{
    if (queryNorm <= 0 || docNorm <= 0)
        return 0;
    
    double dot = 0;
    for (const auto& [word, qWeight] : queryWeights)
    {
        auto it = docWeights.find(word);
        if (it != docWeights.end())
            dot += it->second * qWeight;
    }
    return dot / (queryNorm * docNorm);
}

SearchResponse SearchEngine::searchBaseline(const string& rawQuery, int k, bool withSnippet) const
{
    if (!isBuilt)
        throw::runtime_error("\n\n\n[Error] Search engine chua duoc build!!!!\n\n\n");
    SearchResponse response;
    auto startTime = chrono::steady_clock::now();

    if (k <= 0)
        return response;
    response.queryVec = vectorizeQuery(rawQuery);
    if (response.queryVec.isEmptyAfterPreprocess || response.queryVec.norm <= 0)
        {
            auto endTime = chrono::steady_clock::now();
            response.elapsedMs = chrono::duration<double, milli>(endTime - startTime).count();
            return response;
        }
    response.candidateCount = static_cast<int>(docs.size());
    vector<SearchResult> allResults;
    for (const auto& doc : docs)
    {
        double score = computeCosine(
            response.queryVec.weights, response.queryVec.norm,
            doc.weights,doc.norm);
        if (isfinite(score) && score > 0)
            allResults.push_back({doc.id, score});
    }
    response.totalMatched = static_cast<int>(allResults.size());
    sort(allResults.begin(), allResults.end(), 
    [](const SearchResult& a, const SearchResult& b)
    {
        if (a.score != b.score)
            return a.score > b.score;
        return a.documentId < b.documentId;
    });

    if (static_cast<int>(allResults.size()) > k)
        allResults.resize(k);
    if (withSnippet)
        for (auto& item: allResults)
            item.snippet = generateSnippet(docs[item.documentId].content, response.queryVec.weights);
    response.results = move(allResults);
    auto endTime = chrono::steady_clock::now();
    response.elapsedMs = chrono::duration<double, milli>(endTime - startTime).count();
    return response;
}

string SearchEngine::generateSnippet(const string& content,
    const unordered_map<string, double>& queryWeights, size_t windowRadius)
{
    if (content.empty())
        return "";
    vector<TokenSpan> spans = tokenizeWithSpans(content);
    size_t matchStart = string::npos;
    size_t matchEnd = 0;
    double bestWeight = -1000000000;
    for (const auto& sp : spans)
    {
        auto it = queryWeights.find(sp.text);
        if (it != queryWeights.end() && bestWeight < it->second)
        {
            bestWeight = it->second;
            matchStart = sp.start;
            matchEnd = sp.start + sp.length;
        }
    }
    if (matchStart == string::npos)
    {
        size_t len = min(content.size(), windowRadius * 2);
        string head = flattenWhiteSpace(content.substr(0, len));
        if (len < content.size())
            head += "...";
        return "[Trich tai lieu] " + head;
    }
    size_t winStart = matchStart > windowRadius ? matchStart - windowRadius : 0;
    size_t winEnd = min(content.size(), matchEnd + windowRadius);
    if (winStart > 0 && !isspace(static_cast<unsigned char>(content[winStart - 1])))
    {
        while (winStart < matchStart && !isspace(static_cast<unsigned char>(content[winStart])))
            winStart++;
        while (winStart < matchStart && isspace(static_cast<unsigned char>(content[winStart])))
            winStart++;
    }
    if (winEnd < content.size() && !isspace(static_cast<unsigned char>(content[winEnd])))
    {
        while (winEnd > matchEnd && !isspace(static_cast<unsigned char>(content[winEnd - 1])))
            winEnd--;
        while (winEnd > matchEnd && isspace(static_cast<unsigned char>(content[winEnd - 1])))
            winEnd--;
    }
    string snippet = flattenWhiteSpace(content.substr(winStart, winEnd - winStart));
    if (winStart > 0)
        snippet = "..." + snippet;
    if (winEnd < content.size())
        snippet += "...";
    return snippet;
}

SearchResponse SearchEngine::searchIndexed(const string& rawQuery, int k, bool withSnippet) const
{
    if (!isBuilt)
        throw::runtime_error("\n\n\n[Error] Search engine chua duoc build!!!!\n\n\n");
    auto startTime = chrono::steady_clock::now();
    SearchResponse response;

    if (k <= 0)
        return response;
    response.queryVec = vectorizeQuery(rawQuery);

    if (response.queryVec.weights.size() == 0 || response.queryVec.norm <= 0)
    {
        auto endTime = chrono::steady_clock::now();
        response.elapsedMs = chrono::duration<double, milli>(endTime - startTime).count();
        return response;
    }

    unordered_set<int> candidateId;
    for (const auto& [word, weight]: response.queryVec.weights)
    {
        auto it = postings.find(word);
        if (it != postings.end())
        {
            response.postingOps += static_cast<int>(it->second.size());
            for (int id : it->second)
                candidateId.insert(id);
        }
    }
    response.candidateCount = candidateId.size();
    vector<SearchResult> allResults;
    allResults.reserve(candidateId.size());
    for (int docId : candidateId)
    {
        double score = computeCosine(
            response.queryVec.weights, response.queryVec.norm,
            docs[docId].weights, docs[docId].norm
        );
        if (score > 0 && isfinite(score))
            allResults.push_back({docId, score, ""});
    }
    response.totalMatched = static_cast<int>(allResults.size());
    sort(allResults.begin(), allResults.end(),
    [](SearchResult& a, SearchResult& b)
    {
        if (a.score == b.score)
            return a.documentId < b.documentId;
        return a.score > b.score;
    }
    );
    if (static_cast<int>(allResults.size()) > k)
        allResults.resize(k);
    if (withSnippet)
        for (auto& item: allResults)
            item.snippet = generateSnippet(docs[item.documentId].content, response.queryVec.weights);
    response.results = move(allResults);
    auto endTime = chrono::steady_clock::now();
    response.elapsedMs = chrono::duration<double, milli>(endTime - startTime).count();
    return response;
}