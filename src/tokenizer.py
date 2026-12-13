from dataclasses import dataclass


@dataclass
class TokenSpan:
    text: str
    start: int
    length: int


def isAsciiAlnum(c: str) -> bool:
    """Kiem tra mot ky tu co phai chu cai hoac chu so thuoc bang ma ASCII hay khong.

    Args:
        c: Ky tu don can kiem tra.

    Returns:
        `True` neu `c` la ky tu chu/so ASCII, nguoc lai `False`.
    """
    return c.isascii() and c.isalnum()


def isAllAlpha(s: str) -> bool:
    """Kiem tra toan bo chuoi co gom cac chu cai ASCII hay khong.

    Args:
        s: Chuoi can kiem tra.

    Returns:
        `True` neu `s` khac rong va moi ky tu deu la chu cai ASCII, nguoc lai `False`.
    """
    if not s:
        return False
    for ch in s:
        if not (ch.isascii() and ch.isalpha()):
            return False
    return True


def loadStopWords(filepath: str) -> set[str]:
    """Doc danh sach tu dung (stop words) tu tep cau hinh.

    Moi dong trong tep duoc tach tu bang `tokenize` truoc khi them vao tap ket qua.

    Args:
        filepath: Duong dan toi tep chua danh sach tu dung.

    Returns:
        Tap hop cac tu dung da duoc chuan hoa ve chu thuong.

    Raises:
        RuntimeError: Neu khong tim thay hoac khong mo duoc tep `filepath`.
    """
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
    """Tach van ban thanh danh sach cac token da chuan hoa ve chu thuong.

    Args:
        text: Chuoi van ban dau vao.

    Returns:
        Danh sach cac token theo dung thu tu xuat hien trong `text`.
    """
    spans = tokenizeWithSpans(text)
    tokens: list[str] = []
    for x in spans:
        tokens.append(x.text)
    return tokens


def preprocess(text: str, stopWords: set[str]) -> list[str]:
    """Tach tu va loc bo cac tu dung khoi van ban dau vao.

    Args:
        text: Chuoi van ban goc can tien xu ly.
        stopWords: Tap hop cac tu dung can loai bo.

    Returns:
        Danh sach cac token sach sau khi da loai bo tu dung.
    """
    rawTokens = tokenize(text)
    cleanTokens: list[str] = []
    for token in rawTokens:
        if token not in stopWords:
            cleanTokens.append(token)
    return cleanTokens


def tokenizeWithSpans(text: str) -> list[TokenSpan]:
    """Tach van ban thanh cac token kem vi tri bat dau va do dai tren chuoi goc.

    Giu nguyen cac hau to ky thuat pho bien nhu `++` (vi du `c++`) va `#`
    (vi du `c#`, `f#`) khi dung ngay sau chuoi toan chu cai ASCII.

    Args:
        text: Chuoi van ban goc can tach tu.

    Returns:
        Danh sach cac doi tuong `TokenSpan` chua token chu thuong, vi tri bat dau
        va do dai tuong ung trong `text`.
    """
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