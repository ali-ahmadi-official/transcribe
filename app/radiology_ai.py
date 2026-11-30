import json
import logging
import re
from functools import lru_cache
from html import escape
from html.parser import HTMLParser
from pathlib import Path

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parent / 'prompts' / 'radiology_system_prompt.txt'

SECTIONS = ['clinical_indication', 'technique', 'comparison', 'findings',
            'impression', 'recommendation', 'limitations']
SECTION_TITLES = {
    'clinical_indication': 'Clinical Indication',
    'technique': 'Technique',
    'comparison': 'Comparison',
    'findings': 'Findings',
    'impression': 'Impression',
    'recommendation': 'Recommendation',
    'limitations': 'Limitations',
}
TITLE_TO_KEY = {v.lower(): k for k, v in SECTION_TITLES.items()}
LANG_PARAM = {'fa': 'Persian', 'en': 'English'}


# ----------------------------- prompt -----------------------------------
@lru_cache(maxsize=1)
def system_prompt():
    # باید همیشه «عیناً» یکسان باشد تا KV-cache مدل برای پیشوند مشترک دوباره استفاده شود
    return PROMPT_PATH.read_text(encoding='utf-8')


def _generate_message(lang, transcript, modality='', body_part='', want_corrected=True):
    msg = (
        "TASK_MODE: GENERATE_REPORT\n\n"
        f"LANGUAGE: {lang}\n\n"
        f"WHISPER_TRANSCRIPT: {transcript}\n\n"
        f"MODALITY: {modality or 'Not specified'}\n\n"
        f"BODY_PART: {body_part or 'Not specified'}\n\n"
        "متن خام Whisper را با رعایت کامل قوانین System Prompt بررسی و اصلاح کن. "
        "سپس گزارش استاندارد رادیولوژی را تولید کن.\n\n"
        "متن اصلاح‌شده و گزارش نهایی باید هر دو در خروجی JSON ارائه شوند.\n\n"
        "هیچ یافته، تشخیص یا اطلاعات پزشکی را که در متن ورودی وجود ندارد اضافه نکن."
    )
    if not want_corrected:
        msg += ("\n\nدر این درخواست corrected_transcript را برابر null بگذار "
                "و فقط report و review_items را کامل کن.")
    return msg


def _edit_message(lang, instruction, current_report_text):
    return (
        "TASK_MODE: EDIT_REPORT\n\n"
        f"LANGUAGE: {lang}\n\n"
        f"PHYSICIAN_INSTRUCTION: {instruction}\n\n"
        f"CURRENT_REPORT:\n{current_report_text}\n\n"
        "دستور پزشک را دقیقاً اجرا کن.\n\n"
        "فقط بخش‌هایی را تغییر بده که پزشک مشخص کرده است. "
        "سایر بخش‌های گزارش باید بدون تغییر باقی بمانند.\n\n"
        "اگر دستور مبهم است یا چند برداشت پزشکی متفاوت از آن ممکن است، "
        "سؤال روشن‌کننده بپرس و گزارش را تغییر نده."
    )


# ----------------------------- JSON schemas -----------------------------
_NSTR = {'type': ['string', 'null']}


def _report_schema():
    return {'type': 'object',
            'properties': {k: _NSTR for k in SECTIONS},
            'required': SECTIONS}


def _review_schema():
    return {'type': 'array',
            'items': {'type': 'object',
                      'properties': {k: _NSTR for k in ('issue', 'source_text', 'reason', 'question')},
                      'required': ['issue', 'source_text', 'reason', 'question']}}


def _generate_schema():
    return {'type': 'object',
            'properties': {
                'task_mode': {'type': 'string'},
                'language': {'type': 'string'},
                'corrected_transcript': _NSTR,
                'report': _report_schema(),
                'review_items': _review_schema(),
            },
            'required': ['task_mode', 'language', 'corrected_transcript', 'report', 'review_items']}


def _edit_schema():
    return {'type': 'object',
            'properties': {
                'task_mode': {'type': 'string'},
                'status': {'type': 'string'},
                'language': {'type': 'string'},
                'question': _NSTR,
                'report': {'anyOf': [_report_schema(), {'type': 'null'}]},
                'changed_sections': {'type': 'array', 'items': {'type': 'string'}},
                'review_items': _review_schema(),
            },
            'required': ['task_mode', 'status', 'language', 'question',
                         'report', 'changed_sections', 'review_items']}


# ----------------------------- LLM call ---------------------------------
def _chat_json(user_msg, schema):
    import time
    from django.conf import settings
    from .llm_loader import get_llm, _infer_lock

    llm = get_llm()
    system = system_prompt()
    max_tokens = getattr(settings, 'LLM_MAX_TOKENS', 4000)

    n_prompt = len(llm.tokenize((system + user_msg).encode('utf-8'), add_bos=False)) + 64
    log.info('radiology prompt tokens ~%s, n_ctx=%s, max_tokens=%s', n_prompt, llm.n_ctx(), max_tokens)
    if n_prompt + max_tokens > llm.n_ctx():
        raise RuntimeError(
            f'پرامپت + خروجی از ظرفیت مدل بیشتر است ({n_prompt}+{max_tokens} > {llm.n_ctx()}). '
            'LLM_N_CTX را در settings افزایش دهید.')

    with _infer_lock:                      # فقط یک تولید در لحظه
        t0 = time.time()
        stream = llm.create_chat_completion(
            messages=[{'role': 'system', 'content': system},
                      {'role': 'user', 'content': user_msg}],
            temperature=0.1,
            repeat_penalty=1.1,
            max_tokens=max_tokens,
            response_format={'type': 'json_object', 'schema': schema},
            stream=True,
        )
        chunks, n, finish = [], 0, None
        for ev in stream:
            ch = ev['choices'][0]
            d = ch['delta'].get('content')
            if d:
                chunks.append(d)
                n += 1
                if n % 50 == 0:
                    log.info('%s tokens, %.0fs', n, time.time() - t0)
            if ch.get('finish_reason'):
                finish = ch['finish_reason']
            if time.time() - t0 > 240:
                raise RuntimeError('تولید گزارش بیش از حد طول کشید.')
        log.info('generation done: %s tokens, %.0fs, finish=%s', n, time.time() - t0, finish)

    raw = re.sub(r'<think>.*?</think>', '', ''.join(chunks), flags=re.S).strip()
    if finish == 'length':
        raise RuntimeError('خروجی مدل به سقف توکن رسید و ناقص ماند؛ LLM_MAX_TOKENS را افزایش دهید.')
    try:
        return json.loads(raw)
    except ValueError:
        m = re.search(r'\{.*\}', raw, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                pass
    raise RuntimeError('خروجی مدل JSON معتبر نبود؛ دوباره تلاش کنید.')


# ----------------------------- normalizers ------------------------------
def _clean_report(rep):
    out = {}
    for k in SECTIONS:
        v = rep.get(k) if isinstance(rep, dict) else None
        v = v.strip() if isinstance(v, str) else None
        out[k] = None if (not v or v.lower() in ('null', 'none')) else v
    return out


def _clean_review_items(items):
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, str):
            it = {'issue': it}
        if not isinstance(it, dict):
            continue
        row = {k: (str(it.get(k)).strip() if it.get(k) else '')
               for k in ('issue', 'source_text', 'reason', 'question')}
        if any(row.values()):
            out.append(row)
    return out


def _norm_key(s):
    t = re.sub(r'[\s_\-]+', ' ', str(s).strip().lower())
    return TITLE_TO_KEY.get(t)


# ----------------------------- text <-> sections ------------------------
class _PlainText(HTMLParser):
    BLOCK = {'p', 'div', 'br', 'h1', 'h2', 'h3', 'ul', 'ol', 'li', 'blockquote'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.lists = [], []

    def handle_starttag(self, tag, attrs):
        if tag in ('ul', 'ol'):
            self.lists.append([tag, 0])
        if tag in self.BLOCK:
            self.parts.append('\n')
        if tag == 'li':
            if self.lists and self.lists[-1][0] == 'ol':
                self.lists[-1][1] += 1
                self.parts.append(f'{self.lists[-1][1]}. ')
            else:
                self.parts.append('- ')

    def handle_endtag(self, tag):
        if tag in ('ul', 'ol') and self.lists:
            self.lists.pop()
        if tag in self.BLOCK:
            self.parts.append('\n')

    def handle_data(self, data):
        self.parts.append(data)


def to_plain(text):
    """متن ساده یا HTML ادیتور را به متن ساده‌ی خط‌به‌خط تبدیل می‌کند."""
    text = text or ''
    if '<' in text and '>' in text:
        p = _PlainText()
        p.feed(text)
        p.close()
        text = ''.join(p.parts)
    lines = [re.sub(r'[ \t\u00a0]+', ' ', ln).strip() for ln in text.splitlines()]
    return '\n'.join(ln for ln in lines if ln)


def parse_sections(plain):
    """اگر متن شبیه گزارش باشد (عنوان‌های Findings/Impression/...)، به بخش‌ها می‌شکند."""
    sections, cur, buf = {}, None, []

    def flush():
        if cur and buf:
            sections[cur] = '\n'.join(buf).strip()

    for line in plain.splitlines():
        key = TITLE_TO_KEY.get(line.strip().strip(':').strip().lower())
        if key:
            flush()
            cur, buf = key, []
        elif cur:
            buf.append(line)
    flush()
    return _clean_report(sections) if sections else {}


def sections_to_text(report):
    return '\n\n'.join(f'{SECTION_TITLES[k]}\n{report[k]}' for k in SECTIONS if report.get(k))


_BULLET = re.compile(r'^[-•*–]\s+')
_NUM = re.compile(r'^[\d۰-۹]+[.)]\s+')


def _section_html(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out, i = [], 0
    while i < len(lines):
        rx = _BULLET if _BULLET.match(lines[i]) else (_NUM if _NUM.match(lines[i]) else None)
        if rx:
            tag, items = ('ul' if rx is _BULLET else 'ol'), []
            while i < len(lines) and rx.match(lines[i]):
                items.append(rx.sub('', lines[i], count=1))
                i += 1
            out.append(f'<{tag}>' + ''.join(f'<li>{escape(t)}</li>' for t in items) + f'</{tag}>')
        else:
            out.append(f'<p>{escape(lines[i])}</p>')
            i += 1
    return ''.join(out)


def report_to_html(report):
    parts = []
    for k in SECTIONS:
        if report.get(k):
            parts.append(f'<h3>{SECTION_TITLES[k]}</h3>' + _section_html(report[k]))
    return ''.join(parts)


# ----------------------------- pipeline ---------------------------------
def _generate_report(lang, transcript):
    from django.conf import settings
    want_corrected = getattr(settings, 'LLM_RETURN_CORRECTED_TRANSCRIPT', True)
    data = _chat_json(_generate_message(lang, transcript, want_corrected=want_corrected),
                      _generate_schema())
    report = _clean_report(data.get('report'))
    if not any(report.values()):
        raise RuntimeError('مدل هیچ بخش قابل‌استفاده‌ای در گزارش تولید نکرد.')
    return {
        'corrected_transcript': (data.get('corrected_transcript') or '').strip(),
        'report': report,
        'review_items': _clean_review_items(data.get('review_items')),
        'clarification': None,
    }


def _edit_report(lang, instruction, current):
    data = _chat_json(_edit_message(lang, instruction, sections_to_text(current)), _edit_schema())
    items = _clean_review_items(data.get('review_items'))
    status = str(data.get('status') or '').strip().lower()

    if status == 'clarification_required':
        return {'report': current, 'review_items': items, 'changed': [],
                'clarification': (data.get('question') or 'دستور مبهم است؛ دقیق‌تر بنویسید.').strip()}
    if status != 'success' or not isinstance(data.get('report'), dict):
        raise RuntimeError('پاسخ مدل برای ویرایش گزارش معتبر نبود.')

    new = _clean_report(data['report'])
    changed = [k for k in (_norm_key(s) for s in data.get('changed_sections') or []) if k]
    final = dict(current)
    for k in changed:                       # فقط بخش‌های اعلام‌شده جایگزین می‌شوند؛
        final[k] = new.get(k)               # بقیه عیناً از نسخه‌ی قبلی می‌مانند
    if not changed:
        items.append({'issue': 'مدل تغییری در گزارش اعمال نکرد', 'source_text': instruction,
                      'reason': 'در changed_sections هیچ بخشی اعلام نشد', 'question': ''})
    return {'report': final, 'review_items': items, 'changed': changed, 'clarification': None}


def run(text, language, doctor_prompt=''):
    """
    text          : متن ادیتور (ساده یا HTML) — یا متن Whisper، یا گزارش فعلی
    language      : 'fa' | 'en'
    doctor_prompt : دستور اختیاری پزشک
    """
    lang = LANG_PARAM.get(language, 'Persian')
    doctor_prompt = (doctor_prompt or '').strip()
    plain = to_plain(text)
    current = parse_sections(plain)

    # متن فعلی خودش گزارش است + دستور داریم -> EDIT_REPORT
    if doctor_prompt and current:
        return _edit_report(lang, doctor_prompt, current)

    gen = _generate_report(lang, plain)
    if not doctor_prompt:
        return gen

    # متن خام + دستور پزشک -> اول GENERATE، بعد EDIT روی گزارش تولیدشده
    ed = _edit_report(lang, doctor_prompt, gen['report'])
    if ed['clarification']:
        gen['review_items'] += [{'issue': 'دستور پزشک مبهم بود و اعمال نشد', 'source_text': doctor_prompt,
                                 'reason': 'مدل سؤال روشن‌کننده داشت', 'question': ed['clarification']}]
        return gen
    gen['report'] = ed['report']
    gen['review_items'] += ed['review_items']
    return gen
