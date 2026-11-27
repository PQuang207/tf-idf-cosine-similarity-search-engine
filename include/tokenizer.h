#pragma once
#include <string>
#include <vector>
#include <unordered_set>

using namespace std;

struct TokenSpan
{
    string text;
    size_t start;
    size_t length;
};

unordered_set<string> loadStopWords(const string& filepath);
vector<string> tokenize(const string& text);
vector<string> preprocess(const string& text, const unordered_set<string>& stopWords);
vector<TokenSpan> tokenizeWithSpans(const string& text);