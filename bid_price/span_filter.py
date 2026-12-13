import re

FORBIDDEN_PREFIX = re.compile(r'^(?:за|до|максимум)\s', re.I)

RANGE = re.compile(r'^(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)', re.I)

def suitable(fragment):
    if FORBIDDEN_PREFIX.match(fragment) or fragment.endswith('?'):
        return False
    match = RANGE.match(fragment)
    if not match:
        return True
    lower, upper = [float(x.replace(',','.')) for x in match.groups()]
    return upper <= lower or upper >= 100 and lower <= 20 and upper % 100 == 0
