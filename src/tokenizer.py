from dataclasses import dataclass


@dataclass
class TokenSpan:
    text: str
    start: int
    length: int


def isAsciiAlnum(c: str) -> bool:
    return c.isascii() and c.isalnum()


def isAllAlpha(s: str) -> bool:
    if not s:
        return False
    for ch in s:
        if not (ch.isascii() and ch.isalpha()):
            return False
    return True


def loadStopWords(filepath: str) -> set[str]:
    try:
        inFile = open(filepath, "r", encoding="utf-8")
    except OSError:
        raise RuntimeError(f"Loi cau hinh: Khong tim thay hoac khong mo duoc file {filepath}!")

    stopWords: set[str] = set()
    with inFile:
        for line in inFile:
            wordsInLine = tokenize(line)
            for word in wordsInLine:
                stopWords.add(word)
    return stopWords


def tokenize(text: str) -> list[str]:
    spans = tokenizeWithSpans(text)
    tokens: list[str] = []
    for x in spans:
        tokens.append(x.text)
    return tokens


def preprocess(text: str, stopWords: set[str]) -> list[str]:
    rawTokens = tokenize(text)
    cleanTokens: list[str] = []
    for token in rawTokens:
        if token not in stopWords:
            cleanTokens.append(token)
    return cleanTokens


def tokenizeWithSpans(text: str) -> list[TokenSpan]:
    spans: list[TokenSpan] = []
    currentToken = ""
    tokenStart = 0
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if isAsciiAlnum(c):
            if not currentToken:
                tokenStart = i
            currentToken += c.lower()
        else:
            if isAllAlpha(currentToken):
                if (i + 1 < n and text[i] == '+' and text[i + 1] == '+' and
                        (i + 2 == n or not isAsciiAlnum(text[i + 2]))):
                    currentToken += "++"
                    i += 1
                elif text[i] == '#' and (i + 1 == n or not isAsciiAlnum(text[i + 1])):
                    currentToken += '#'
            if currentToken:
                spans.append(TokenSpan(currentToken, tokenStart, len(currentToken)))
                currentToken = ""
        i += 1
    if currentToken:
        spans.append(TokenSpan(currentToken, tokenStart, len(currentToken)))
    return spans