import csv

import json

import math

import os

import re

import sys

import time

from collections import Counter

from pathlib import Path

import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import GroupKFold

from threadpoolctl import threadpool_limits

NONE = 'NONE'

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')

SPACE = r'[ \u00a0\u202f]'

TAG = re.compile(r'<[A-Z_0-9#:-]+>')

NUMBER = re.compile(r'\d+(?:(?:[.,:]|[ \u00a0\u202f])\d{3})+(?!\d)|\d+(?:[.,]\d+)?')

CUR = r'(?:руб(?:лей|ля|ль|ле)?|р(?:уб)?|рэ|₽|€|\$|usd|eur|доллар(?:ов|а)?|дирхам(?:ов)?)'

SCALE = r'(?:тысяч(?:ами|у|а|и|е)?|тысч|тыс|тыщ[ау]?|тисич|тисяч|тыч|тым|тсч|ты|тир|тыр|тис|тыс|тч|тр|рт|т(?:[ .]?р[.]?)?|кк|к(?:у)?|k|миллион(?:ов|а)?|мил[ьи]он(?:ов|а)?|млн|мил[ь]?|мл|лям(?:ов|а|он)?|лимон(?:ов|а)?|м|л|сот(?:ен)?)'

UNIT = re.compile(rf'{SPACE}*(?:(?:{SCALE})(?![а-яёa-z])(?:\.?{SPACE}*{CUR}(?![а-яёa-z]))?|{CUR}(?![а-яёa-z])|нал|штук|лур|рку|н)(?![а-яёa-z])\.?', re.I)

ONE = ('ноль нуль один одна одну одно два две три четыре пять шесть семь восемь девять '
       'десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать '
       'семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят '
       'семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот '
       'семьсот восемьсот девятьсот полтора полторы пару единичку пят пятьсят двестиписят').split()

MONEY_WORD = ('сотка сотку сотки соток полтинник полтос десятка десятку пятёрку пятерку '
              'тыща тыщу тыщи полтысячи полмиллиона мильон милион миллион миллиона миллионов '
              'тысяча тысячи тысячу тысяч тысяче лям ляма лямов лямон лимон лимона').split()

WORD_AMOUNT = re.compile(rf'\b(?:{"|".join(ONE + MONEY_WORD)})(?:{SPACE}+(?:{"|".join(ONE + MONEY_WORD)}))*\b', re.I)

AFTER = re.compile(rf'(?:{SPACE}*/{SPACE}*(?:мес(?:яц)?|час|сутки|м[²2]|кв\.?{SPACE}*м\.?|кг|куб)\b|{SPACE}*\+{SPACE}*(?:счетчики|счётчики|коммуналка|ку\b)|{SPACE}+(?:в{SPACE}+(?:мес(?:яц)?|час)|нал|штук|ндс|ежемесячный|сутки)\b)', re.I)

TOKENS = re.compile(r'[a-zа-яё]+|<\w+>|\d+|[?!+.,:;/%₽$€–—\-]', re.I)

SHAPE = re.compile(r'\d+')

SPACE_RE = re.compile(r'\s+')

REMAINDER = re.compile(rf'{SPACE}+(\d{{2,3}})(?!\d)')

AFTER_SEGMENT = re.compile(rf'^{SPACE}*(?:[-–—/]|до\b|или\b){SPACE}*$', re.I)

VALUES = dict(zip(ONE[:30], [0,0,1,1,1,1,2,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,30,40,50,60]))

VALUES.update({'семьдесят':70,'восемьдесят':80,'девяносто':90,'сто':100,'двести':200,'триста':300,
               'четыреста':400,'пятьсот':500,'шестьсот':600,'семьсот':700,'восемьсот':800,
               'девятьсот':900,'полтора':1.5,'полторы':1.5,'пару':2,'единичку':1,'пятьсят':50,'двестиписят':250})

TRIGGERS = tuple(re.compile(x,re.I) for x in (
    r'\bза\b', r'\bдо\b', r'\bот\b', r'\bмаксим\w*|\bкрай\b|\bпотолок\b|\bне (?:более|дороже)\b',
    r'\bбюджет\w*|\bрасполага\w*|\bпо деньгам\b|\bна руках\b|\bмогу предлож\w*',
    r'\bзабер\w*|\bбер[уеё]\w*|\bзабира\w*|\bзабрать\b|\bвозьм\w*|\bвзять\b',
    r'\bкуп(?:лю|им|ить|люсь|ите)\b|\bпокупа\w*|\bприобр\w*',
    r'\bотдад\w*|\bотда[лйт]\w*|\bпрода(?:шь|дите|ете|ть)\b|\bуступ\w*|\bсдела(?:ете|й)\w*',
    r'\bрассмотр\w*|\bустро\w*|\bсоглас\w*|\bподой\w*|\bготов\w*|\bсомож\w*',
    r'\bдоговор\w*|\bдава\w*|\bторг\w*|\bскид\w*|\bскин\w*|\bсниз\w*',
    r'\bсегодня\b|\bзавтра\b|\bсейчас\b|\bсразу\b|\bналич\w*',
    r'\bдостав\w*|\bкомис\w*|\bзалог\w*|\bпредоплат\w*|\bаванс\w*',
    r'\bдоплат\w*|\bобмен\w*|\bпредлаг\w*|\bпредлож\w*',
    r'\bсколько\b|\bстоит\b|\bстоим\w*|\bцен[ауеы]\b',
    r'\bгод\w*|\bгода\b|\bвыпуск\w*|\bпробег\w*|\bдата\b',
    r'\b(?:час|минут|секунд|дне|суток|дня|дней|часов|сутки)\w*\b',
    r'\b(?:км|мм|см|кг|гб|gb|кв|штук|адрес|улиц|номер|дом)\w*\b|<address',
    r'\b(?:площадь|соток|метр|сотк|этаж|квадрат|комнат|сотки)\w*\b',
    r'\b(?:дорого|дешевле|дороже|ниже|меньше|больше|выше)\b',
    r'\b(?:ищ[уе]|интерес\w*|реально|можно|возмож\w*|подходит|согласны)\b',
    r'\b(?:привет|здравств\w*|добрый|доброе|доброго|доброй)\b',
    r'\b(?:не|нет|только|без|с|а|а если|либо|или)\b',
    r'\b(?:телефон|ватсап|позвон\w*|звон\w*|напиш\w*)\b',
    r'\b(?:долг|в кредит|в рассрочку|ипотек|счетчик|ку\b|коммунал)\w*',
))

SPECIAL = re.compile(r'''(?ix)
    \d+\s*[.'’]\s*\d+(?:\s*[.'’]\s*\d+)*
    |\d+\s+(?:млн|миллион|лям|мл|м|л)\.?\s*\.{0,2}\s*\d{2,3}(?!\d)(?:[.,]\d{3})?(?:\s*(?:тр|тысяч|тыс\.?|т\.?р?\.?|₽|р)\b)?
    |\d+(?:млн|миллион|миль|лям|м|л)\.?\s*\.{0,2}\s*\d{2,3}(?!\d)(?:[.,]\d{3})?(?:\s*(?:тр|тысяч|тыс\.?|т\.?р?\.?|₽|р)\b)?
    |\b(?:тысяч|тыс\.?|лям|миллион|мил\.?|рубля)\s+(?:за\s+)?\d+\b
    |\bтр[её]хсот\b
    |\d+(?:[.,]\d+)?\s*(?:тыш|тиш|ть|мр|ха[зз]ор|ҳазор)\b
    |\d+(?:[.,]\d+)?\s*(?:[₽$€]|тыс(?![а-яё])\.?|тр(?![а-яё])\.?)
    |\d{1,3}(?:[.,]\d+)?\s*[-–—/]\s*\d{1,3}(?:[.,]\d+)?(?:\s*(?:тыс|тр|к|тыщ)(?![а-яё]))?
    |\d+(?:[.,]\d+)?\s*(?:рублей|руб|р|тр)?\s+(?:за\s+(?:человека|квадрат|куб|метр)|в\s+сутки|с\s+(?:ндс|ку))\b
    |\d+(?:[.,]\d+)?\s*\+\s*\d{4,}
    |\d+(?:[.,]\d+)?\.(?!\d)
    ''')

def read_split(directory, stem):
    with (directory / (stem + '.csv')).open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row['messages'] = json.loads(row.pop('payload'))
    return rows

def candidate_spans(message):
    masked = TAG.sub(lambda match: ' ' * len(match[0]), message)
    spans = set()
    for whole in SPECIAL.finditer(masked):
        start, stop = whole.span()
        fragment = whole[0].rstrip()
        stop = start + len(fragment)
        spans.add((start, stop))
        if fragment.endswith('.'):
            spans.add((start, stop - 1))
        unit = UNIT.match(masked, stop)
        if unit:
            spans.add((start, unit.end()))
            if masked[unit.end() - 1] == '.':
                spans.add((start, unit.end()-1))
    for core in NUMBER.finditer(masked):
        start, stop = core.span()
        base_stops = [stop]
        internal = re.search(r'[ .,:\u00a0\u202f]', core[0])
        if internal:
            base_stops.append(start + internal.start())
        for end in base_stops:
            spans.add((start, end))
        if internal and core[0][internal.start()].isspace():
            for component in re.finditer(r'\d+', core[0]):
                spans.add((start, start + component.end()))
        unit = UNIT.match(masked, stop)
        if unit:
            tail = masked[stop:unit.end()]
            end = unit.end()
            for variant in re.finditer(r'[а-яёa-z]+|[₽$€.]', tail, re.I):
                spans.add((start, stop + variant.end()))
            for extra in [AFTER.match(masked, end), REMAINDER.match(masked, end) if re.search(r'млн|мил|лям', tail, re.I) else None]:
                if extra:
                    spans.add((start, extra.end()))
            if end > stop and message[end - 1] == '.':
                spans.add((start, end - 1))
        extra = AFTER.match(masked, stop)
        if extra:
            spans.add((start, extra.end()))
        if start > 0 and masked[start - 1] in '₽$€':
            spans.add((start - 1, stop))
        if start > 1 and masked[start - 2] in '₽$€' and masked[start - 1].isspace():
            spans.add((start - 2, stop))
        if start > 2 and masked[start - 2:start].lower() == 'а ' and masked[start-3:start-2].lower() == 'з':
            spans.add((start - 3, stop))
        if start > 9 and masked[start-9:start].lower() == 'максимум ':
            spans.add((start - 9, stop))
    for match in WORD_AMOUNT.finditer(masked):
        terms = list(re.finditer(r'\S+', match[0]))
        for i in range(len(terms)):
            start = match.start() + terms[i].start()
            for term in terms[i:i+5]:
                stop = match.start() + term.end()
                spans.add((start, stop))
            unit = UNIT.match(masked, match.end())
            if unit:
                spans.add((start, unit.end()))
                if masked[unit.end() - 1] == '.':
                    spans.add((start, unit.end() - 1))
    return sorted(spans)

def price_value(fragment, vertical):
    lower = fragment.lower()
    number = NUMBER.search(lower)
    scale = 1
    if number:
        raw = number[0]
        if re.fullmatch(r'\d+(?:[ .,\u00a0\u202f:]\d{3})+', raw):
            amount = float(re.sub(r'\D', '', raw)[:18])
        else:
            amount = float(re.sub(r'[ \u00a0\u202f]', '', raw).replace(',', '.').replace(':', '.')[:18].rstrip('.'))
        tail = lower[number.end():].strip()
        if re.match(r'(?:млн|мил|миль|лям|лимон|м\b|мл\b|л\b|кк)', tail):
            scale = 1_000_000
        elif re.match(r'(?:ты|тис|тсч|тыч|тр|тч|рт|т(?=\b|\W)|к(?=\b|у\b)|k\b)', tail):
            scale = 1_000
        elif not re.match(r'(?:руб|р\b|[₽$€]|usd|eur)', tail):
            if vertical in ('Transport', 'Realty') and 1 <= amount < 2000:
                scale = 1_000_000 if vertical == 'Realty' and 1 <= amount < 15 else 1_000
                if vertical == 'Transport' and 1 <= amount <= 8 and any(x in raw for x in '.,'):
                    scale = 1_000_000
        return amount, scale
    total, group = 0, 0
    for word in lower.split():
        if word in VALUES:
            group += VALUES[word]
        elif re.match(r'мил|лям|лимон', word):
            total += (group or 1) * 1_000_000
            group = 0
        elif re.match(r'тыс|тыщ', word):
            total += (group or 1) * 1000
            group = 0
        else:
            total += {'полмиллиона':500_000, 'сотка':100, 'сотку':100, 'полтинник':50,
                      'полтос':50, 'десятка':10, 'десятку':10, 'полтысячи':500}.get(word, 0)
    return total + group, 1

def tokens(raw):
    cleaned = TAG.sub(lambda m: re.sub(r'[-:#\d]', '', m[0]), raw)
    return ['N' if t[0].isdigit() else t for t in TOKENS.findall(cleaned.lower())]

def normalized(raw):
    masked = TAG.sub(lambda m: re.sub(r'[-:#\d]', '', m[0]).lower(), raw)
    return SPACE_RE.sub(' ', SHAPE.sub('0', masked.lower()))

def word_features(left, right, fragment, before, after, prev, following, vertical):
    lt = tokens(left[-250:])
    rt = tokens(right[:250])
    whole = lt[-16:] + ['candidatetoken'] + rt[:16]
    ff = ' '.join(tokens(fragment)).replace(' ', '_')
    features = ['vertical=' + vertical, 'form=' + ff, 'vform=' + vertical + '_' + ff]
    for name, parts in [('w', whole), ('l', lt[-8:]), ('r', rt[:8]),
                        ('p', tokens(before)[:12]), ('s', tokens(after)[:14]),
                        ('b', tokens(prev)[:12]), ('f', tokens(following)[:12])]:
        for n in (1, 2, 3) if name in 'wlr' else (1, 2):
            features.extend(name + '=' + '_'.join(parts[i:i+n]) for i in range(len(parts) - n + 1))
    features.extend(f'l{i}={t}' for i, t in enumerate(reversed(lt[-5:])))
    features.extend(f'r{i}={t}' for i, t in enumerate(rt[:5]))
    features.extend((
        'l1form=' + '_'.join(lt[-1:] + [ff]), 'r1form=' + '_'.join([ff] + rt[:1]),
        'near=' + '_'.join(lt[-2:] + ['mark'] + rt[:2]),
        'bounds=' + '_'.join(lt[-1:] + ['mark'] + rt[:1]),
    ))
    features.extend('v=' + vertical + '_' + t for t in dict.fromkeys(whole))
    return ' '.join(features)

def dense_features(message, start, end, value, scale, i, entries, earlier_seller, later_seller,
                   neigh_before, neigh_after, vertical):
    left = message[:start]
    right = message[end:]
    fragment = message[start:end]
    lstrip, rstrip = left.rstrip(), right.lstrip()
    first = start == 0 or not lstrip
    last = not rstrip or not any(c.isalnum() for c in rstrip)
    matched = NUMBER.search(fragment)
    digits = SHAPE.findall(fragment)
    lengths = [len(d) for d in digits]
    target_value = value * scale
    seller_vals = [float(t.replace(',', '.')) for t in re.findall(r'\d{1,12}(?:[.,]\d{1,5})?', TAG.sub('', earlier_seller + ' ' + later_seller))]
    numeric = [
        *[vertical == cat for cat in VERTICALS], i, len(entries), i / max(len(entries)-1,1),
        sum(not side for side, _ in entries[:i]), sum(not side for side, _ in entries[i+1:]),
        len(message), start, len(right), start / max(len(message), 1), len(fragment),
        first, last, len(lstrip.rsplit('\n', 1)[-1]), len(rstrip.split('\n', 1)[0]),
        len(TOKENS.findall(left)), len(TOKENS.findall(right)),
        '\n' in message, '<VOICE>' in message, '?' in message, '!' in message,
        sum(c.isalpha() for c in message), sum(c.isdigit() for c in message),
        len(digits), max(lengths, default=0), len(lengths) and lengths[0],
        math.log1p(value), math.log1p(target_value), math.log10(scale),
        1900 <= value <= 2035, value % 10 == 0, value % 50 == 0, value % 100 == 0,
        value % 1000 == 0, value == int(value),
        bool(matched), bool(matched and matched.end() != len(fragment)),
        sum(c.isalpha() for c in fragment),
        *[symbol in fragment for symbol in (' ', '\u00a0', '\u202f', '.', ',', '/', '+', '₽', '$', '€')],
        *[bool(re.search(pat, fragment, re.I)) for pat in (r'руб',r'р\.?$',r'ты',r'млн|мил|лям',r'т([. ]?р)?\.?$',r'[кk]$',r'^за\s',r'\.$',r'\bнал',r'\d[,.]\d{3}\b')],
        *[bool(lstrip.endswith(c)) for c in ('?', '.', ',', ':', '-', '–', '—', '+', '/', '(')],
        *[bool(rstrip.startswith(c)) for c in ('?', '.', ',', ':', '-', '–', '—', '+', '/', ')')],
        bool(left and left[-1].isspace()), bool(right and right[0].isspace()),
        bool(left and left[-1].isalpha()), bool(right and right[0].isalpha()),
        bool(left and left[-1].isdigit()), bool(right and right[0].isdigit()),
        bool(lstrip and lstrip[-1].isdigit()), bool(rstrip and rstrip[0].isdigit()),
        bool(re.search(r'\d\s*(?:[–—-]|до|или)\s*$', left, re.I)),
        bool(re.match(r'\s*(?:[–—-]|до|или)\s*\d', right, re.I)),
        bool(UNIT.match(right)), len(seller_vals),
        any(value == val and value > 0 for val in seller_vals),
        any(target_value == val and value > 0 for val in seller_vals),
        min([abs(math.log1p(value)-math.log1p(val)) for val in seller_vals] or [99]),
        min([abs(math.log1p(target_value)-math.log1p(val)) for val in seller_vals] or [99]),
        len(earlier_seller), len(later_seller), len(neigh_before), len(neigh_after),
        '?' in earlier_seller, '?' in later_seller,
        bool(re.search(r'нет|мало|ниже|дорог|отказ|не\s+смогу|не\s+интерес', later_seller, re.I)),
        bool(re.search(r'сколько|предлож|бюджет|торг', earlier_seller, re.I)),
    ]
    numeric.extend((
        len(re.findall(r'[.,]', fragment)), sum(c.isalpha() for c in lstrip[-12:]),
        sum(c.isalpha() for c in rstrip[:12]), len(TAG.findall(message)),
        len(WORD_AMOUNT.findall(message)), len(NUMBER.findall(message)),
        bool(re.search(r'^\s*(?:а |ну |за |до |по |от )*$', left, re.I)),
        bool(re.fullmatch(r'\s*(?:это\s+|а\s+)?(?:ваша|ваш|конечная|окончательная)\s*', left, re.I)),
        bool(re.search(r'\b(?:вам |мне |вы |я )?предлага(?:ли|ют|ет)', message, re.I)),
        bool(re.search(r'\b(?:договорились|устраивает|подходит|согласен|по рукам)\b', neigh_after, re.I)),
        bool(re.search(r'\b(?:согласен|по рукам|устраивает|готов|подходит)\b', neigh_before, re.I)),
        value >= 1 and str(int(value)).lstrip('-')[0] in '125',
        bool(re.match(r'\s*(?:₽|рубл|тысяч|тыс\b|миллион|млн\b|к\b|р\b|тр\b)', right, re.I)),
        bool(re.search(r'\b(?:рубл|тысяч|тыс\b|миллион|млн\b)\s*$', left, re.I)),
    ))
    for pattern in TRIGGERS:
        numeric.extend((bool(pattern.search(left[-22:])), bool(pattern.search(right[:25])),
                        bool(pattern.search(left)), bool(pattern.search(right))))
    return numeric

def collect(rows, part):
    dense, words, chars, labels, groups, records, bounds = [], [], [], [], [], [], [0]
    started = time.monotonic()
    for group, row in enumerate(rows):
        entries = [(m['side'], m.get('text') or '') for m in row['messages']]
        vertical = row['vertical']
        group_records = []
        last_seller = ''
        next_sellers = [''] * len(entries)
        next_seller = ''
        for i in range(len(entries)-1,-1,-1):
            next_sellers[i] = next_seller
            if entries[i][0] is True and entries[i][1].strip():
                next_seller = entries[i][1]
        for i, (side, message) in enumerate(entries):
            if side is True:
                last_seller = message or last_seller
                continue
            spans = candidate_spans(message)
            prev = entries[i-1][1] if i else ''
            following = entries[i+1][1] if i+1 < len(entries) else ''
            for start, end in spans:
                fragment = message[start:end]
                value, scale = price_value(fragment, vertical)
                num = dense_features(message, start, end, value, scale, i, entries, last_seller,
                                     next_sellers[i], prev, following, vertical)
                num.extend((len(spans), sum(other_start == start for other_start, _ in spans),
                            sum(other_end == end for _, other_end in spans),
                            sum(other_start == start and other_end < end for other_start, other_end in spans)))
                words.append(word_features(message[:start], message[end:], fragment, last_seller[:150],
                                           next_sellers[i][:150], prev[:150], following[:150], vertical))
                chars.append(normalized(message[max(0,start-42):start] + ' <amt>' + fragment + '</amt> ' +
                                        message[end:end+46]))
                dense.append(num)
                labels.append(fragment == row.get('target', NONE))
                groups.append(group)
                group_records.append((fragment, i, start, end, value * scale))
        if group_records:
            max_amount = max(r[-1] for r in group_records)
            last_turn = max(r[1] for r in group_records)
            common = Counter(r[0] for r in group_records)
            for record, numeric in zip(group_records, dense[-len(group_records):]):
                fragment, i, start, end, amount = record
                numeric.extend((len(group_records), common[fragment], last_turn - i,
                                math.log1p(max_amount) - math.log1p(amount),
                                len({r[1] for r in group_records})))
        records.extend(group_records)
        bounds.append(len(records))
    covered = len({g for g, label in zip(groups, labels) if label})
    expected = sum(row.get('target', NONE) != NONE for row in rows)
    print(f'{part}: {len(records):,} candidates, coverage {covered}/{expected}, {time.monotonic()-started:.1f}s', flush=True)
    return dict(dense=np.asarray(dense, dtype=np.float32), words=words, chars=chars,
                labels=np.asarray(labels, dtype=np.int8), groups=np.asarray(groups),
                records=records, bounds=bounds)

def group_features(data, raw_scores):
    features = []
    features.extend(raw_scores.T)
    for column in raw_scores.T:
        pool = np.full((len(column), 16), -12, dtype=np.float32)
        for start, stop in zip(data['bounds'], data['bounds'][1:]):
            if start == stop:
                continue
            records = data['records'][start:stop]
            scores = column[start:stop]
            order = np.argsort(-scores)
            best = order[0]
            max_score = scores[best]
            best_in_turn = {}
            best_at_start = {}
            score_by_fragment = {}
            for r, p in zip(records, scores):
                best_in_turn[r[1]] = max(best_in_turn.get(r[1], -25), p)
                best_at_start[r[1:3]] = max(best_at_start.get(r[1:3], -25), p)
                score_by_fragment.setdefault(r[0], []).append(p)
            max_values = [max((r[-1] for r, s in zip(records, scores) if s >= max_score - margin), default=0)
                          for margin in (1.0, 2.5)]
            for index, (fragment, turn, left, right, amount) in enumerate(records):
                other = next((scores[k] for k in order if records[k][0] != fragment), -12)
                same_start = max((s for r, s in zip(records, scores)
                                  if r[1:3] == (turn,left) and r[3] != right), default=-12)
                other_turn = max((s for r, s in zip(records, scores) if r[1] != turn), default=-12)
                pool[start+index] = [
                    max_score, scores[index] - max_score, scores[index] - other,
                    scores[index] - same_start, scores[index] - other_turn,
                    turn - records[best][1], math.log1p(amount) - math.log1p(records[best][-1]),
                    math.log1p(amount) - math.log1p(max_values[0]), math.log1p(amount) - math.log1p(max_values[1]),
                    (scores > scores[index]).sum(),
                    best_in_turn[turn], scores[index] - best_at_start[(turn,left)],
                    sum(v > scores[index] - 1 for v in score_by_fragment[fragment]),
                    sum(r[-1] > amount and s > scores[index] - 2 for r,s in zip(records,scores)),
                    sum(r[-1] < amount and s > scores[index] - 2 for r,s in zip(records,scores)),
                    sum(r[1] > turn and s > scores[index] - 2 for r,s in zip(records,scores)),

                ]
        features.extend(pool.T)
    return np.column_stack((data['dense'], *features))

def train_sparse(train, val, test, train_rows):
    out = [np.zeros((len(data['labels']), 2), dtype=np.float32) for data in (train, val, test)]
    chat_ids = np.asarray([row['chat_id'] for row in train_rows])
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=315).split(
        train['labels'], groups=chat_ids[train['groups']]))
    specifications = [
        ('words', CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=3,
                                  binary=True, dtype=np.float32), 0.30),
        ('chars', TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=5,
                                  max_features=160_000, sublinear_tf=True, dtype=np.float32), 9.0),
    ]
    for column, (key, vectorizer, regularization) in enumerate(specifications):
        started = time.monotonic()
        x = vectorizer.fit_transform(train[key])
        x_val = vectorizer.transform(val[key])
        x_test = vectorizer.transform(test[key])
        for fold, (fit, held) in enumerate(folds, start=1):
            model = LogisticRegression(solver='liblinear', C=regularization, max_iter=160)
            model.fit(x[fit], train['labels'][fit])
            out[0][held, column] = model.decision_function(x[held])
            out[1][:, column] += model.decision_function(x_val) / len(folds)
            out[2][:, column] += model.decision_function(x_test) / len(folds)
            print(f'{key} fold {fold}: {time.monotonic()-started:.1f}s', flush=True)
    return out

def top_predictions(data, probabilities):
    result = []
    for start, stop in zip(data['bounds'], data['bounds'][1:]):
        if start == stop:
            result.append((NONE, 0.0))
        else:
            relative = int(np.argmax(probabilities[start:stop]))
            idx = start + relative
            result.append((data['records'][idx][0], float(probabilities[idx])))
    return result

def score(rows, predictions, thresholds):
    stats = {v: [0,0,0] for v in VERTICALS}
    for row, (fragment, probability) in zip(rows, predictions):
        cat = row['vertical']
        guess = fragment if probability >= thresholds[cat] else NONE
        answer = row['target']
        stats[cat][0] += guess != NONE
        stats[cat][1] += answer != NONE
        stats[cat][2] += guess != NONE and guess == answer
    return {v: (2*c/(p+t) if p+t else 0, p,t,c) for v,(p,t,c) in stats.items()}

def report(rows, predictions, thresholds):
    metrics = score(rows, predictions, thresholds)
    macro = sum(s[0] for s in metrics.values()) / len(metrics)
    print('macro', round(macro, 6), 'thresholds', thresholds, 'F1/P/T/C', metrics, flush=True)
    return macro
