#pragma once
#include <unordered_map>
#include <string>
#include <vector>
#include "document.h"
#include <unordered_set>

struct QueryVector
{
    unordered_map<string, double> weights;
    double norm = 0;
    vector<string> unknownWords;
    bool isEmptyAfterPreprocess = false;
};

struct SearchResult
{
    int documentId = -1;
    double score = 0;
    string snippet;
};

struct SearchResponse
{
    QueryVector queryVec;
    int totalMatched = 0;
    int candidateCount = 0;
    int postingOps = 0;
    double elapsedMs = 0;
    vector<SearchResult> results;
};

class SearchEngine
{
private:
    bool isBuilt = false;
    int skippedFilesCount = 0;
    unordered_set<string> stopWords;
    vector<Document> docs;
    unordered_map<string, int> df;
    unordered_map<string, double> idf;
    unordered_map<string, vector<int> >postings;
public:
    void build(const string& folderPath, const string& stopWordsPath);
    QueryVector vectorizeQuery(const string& rawQuery) const;
    
    static double computeCosine(
        const unordered_map<string, double>& queryWeights,
        double queryNorm,
        const unordered_map<string, double>& docWeights,
        double docNorm
    );
    static string generateSnippet(
        const string& content,
        const unordered_map<string, double>& queryWeights,
        size_t windowRadius = 60
    );

    SearchResponse searchBaseline(const string& rawQuery, int k = 5, bool withSnippet = true) const;
    SearchResponse searchIndexed(const string& rawQuery, int k = 5, bool withSnippet = true) const;

    const vector<Document>& getDocument() const;
    const unordered_map<string, int>& getDF() const;
    const unordered_map<string, double>& getIDF() const;
    const unordered_set<string>& getStopWords() const;
    const unordered_map<string, vector<int> >& getPostings() const;
    int getSkippedFilesCount() const;
};

