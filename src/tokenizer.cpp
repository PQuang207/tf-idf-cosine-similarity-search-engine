#include "../include/tokenizer.h"
#include <fstream>
#include <cctype>
#include <stdexcept>
#include <iostream>

using namespace std;

static bool isAsciiAlnum(char c)
{
    unsigned char uc = static_cast<unsigned char>(c);
    return uc < 128 && isalnum(uc);
}

static bool isAllAlpha(const string& s)
{
    if (s.empty())
        return false;
    for (char ch: s)
        if (!isalpha(static_cast<unsigned char>(ch)))
            return false;
    return true;
}

unordered_set<string> loadStopWords(const string& filepath)
{
    ifstream inFile(filepath);
    if (!inFile.is_open())
    {
        throw runtime_error("Loi cau hinh: Khong tim thay hoac khong mo duoc file " + filepath + "!");
    }
    unordered_set<string> stopWords;
    string line;
    while (getline(inFile, line))
    {
        vector<string> wordsInLine = tokenize(line);
        for (const string& word : wordsInLine)
            stopWords.insert(word);
    }
    return stopWords;
}

vector<string> tokenize(const string& text)
{
    vector<TokenSpan> spans = tokenizeWithSpans(text);
    vector<string> tokens;
    tokens.reserve(spans.size());
    for (const auto& x: spans)
        tokens.push_back(x.text);
    return tokens;
}

vector<string> preprocess(const string& text, const unordered_set<string>& stopWords)
{
    vector<string> rawTokens = tokenize(text);
    vector<string> cleanTokens;
    for (const string& token : rawTokens)
        if (stopWords.find(token) == stopWords.end())
            cleanTokens.push_back(token);
    return cleanTokens;
}

vector<TokenSpan> tokenizeWithSpans(const string& text)
{
    vector<TokenSpan> spans;
    string currentToken;
    size_t tokenStart = 0;
    auto n = text.size();
    for (size_t i = 0; i < n; i++)
    {
        char c = text[i];
        if (isAsciiAlnum(c))
        {
            if (currentToken.empty())
                tokenStart = i;
            unsigned char uc = static_cast<unsigned char>(c); 
            currentToken += tolower(uc); // can kiem tra lai tolower
        }
        else
        {
            if (isAllAlpha(currentToken))
            {
                if (i + 1 < n && text[i] == '+' && text[i + 1] == '+' &&
                    (i + 2 == n || !isAsciiAlnum(text[i + 2])))
                    {
                        currentToken += "++";
                        i++;
                    }
                else if (text[i] == '#' && (i + 1 == n || !isAsciiAlnum(text[i + 1])))
                    currentToken += '#';
            }
            if (!currentToken.empty())
            {
                spans.push_back({currentToken, tokenStart, currentToken.size()});
                currentToken.clear();
            }
        }
    }
    if (!currentToken.empty())
        spans.push_back({currentToken, tokenStart, currentToken.size()});
    return spans;
}