#!/usr/bin/env python3
"""Character-level constraint data in en / zh / ar: extends code/synth_ifcons.py (imported, not modified).

* en / zh: the 17 original tasks of synth_ifcons.py plus zh_quotes / zh_json.
* ar (new): no-comma (both "،" and ","), end phrase, bullets, paragraphs, word count, quotes «», JSON, repeat-then-answer,
  and Arabic-specific ones: remove diacritics (tashkeel U+064B-U+0652, U+0670), Western digits -> Arabic-Indic digits
  (٠-٩) and back.
Every task returns (instruction, reply, check); the reply is built by code and check is a separate predicate.
verify500(task, paragraph, reply) rebuilds the task from its stored seed and runs the check on the given reply, so a
row can be re-verified later from the jsonl alone.
"""
import json, random, re, sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_ifcons as S0     # noqa: E402

SEP = S0.SEP
AR_END = ['هل هناك أي شيء آخر يمكنني المساعدة فيه؟', 'هذا كل ما في الأمر.', 'أتمنى أن يكون ذلك مفيدًا.']
TASHKEEL = re.compile('[ً-ْٰ]')
W2I = str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩')
I2W = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')

BUILTIN = {
    'en': ['The river rises in the northern hills. It flows south for two hundred miles, passing three towns. Farmers use its water for wheat, '
           'barley and rice. In spring, floods are common. The city built a dam in 1952.',
           'Honeybees live in colonies of up to sixty thousand workers. A single queen lays the eggs, while workers gather nectar, build wax '
           'combs and guard the hive. Drones exist only to mate. In winter, the bees cluster together and shiver to keep the queen warm.',
           'The printing press changed how ideas spread in Europe. Books became cheaper, and more people learned to read. Scholars could '
           'compare identical copies of a text. Within fifty years, millions of books had been printed.'],
    'zh': ['这条河发源于北部山区。它向南流了两百多公里，经过三个城镇。农民用河水灌溉小麦、大麦和水稻。春天经常发洪水。这座城市在一九五二年修了水坝。',
           '蜜蜂以群体方式生活，一个蜂群最多有六万只工蜂。蜂王负责产卵，工蜂采蜜、筑巢、守卫蜂巢。雄蜂只负责交配。冬天，蜜蜂聚成一团，靠振动翅膀取暖。',
           '印刷术改变了思想传播的方式。书变得便宜了，识字的人越来越多。学者可以比较内容完全相同的版本。五十年里，印出的书达到数百万册。'],
    'ar': ['يقع نهر النيل في شمال شرق أفريقيا، ويبلغ طوله نحو 6650 كيلومترًا. ينبع من منطقة البحيرات العظمى ويصب في البحر الأبيض المتوسط. '
           'اعتمد المصريون القدماء على فيضانه السنوي في الزراعة. وفي عام 1970 اكتمل بناء السد العالي في أسوان. يمر النهر بعدة دول، منها السودان ومصر.',
           'تُعدّ الخلية الوحدة الأساسية للحياة. تحتوي الخلية على غشاء يفصلها عن محيطها، وعلى مادة وراثية تحمل التعليمات اللازمة لنموها. '
           'تنقسم الخلايا لتكوين خلايا جديدة. يتكون جسم الإنسان من تريليونات الخلايا. وتختلف الخلايا في أشكالها ووظائفها.',
           'ذَهَبَ الطَّالِبُ إِلَى المَكْتَبَةِ صَبَاحًا. قَرَأَ كِتَابًا عَنْ تَارِيخِ العُلُومِ. ثُمَّ كَتَبَ مُلَخَّصًا قَصِيرًا. وَفِي المَسَاءِ عَادَ إِلَى بَيْتِهِ سَعِيدًا.',
           'بدأت الرحلة في الساعة 7 صباحًا، وقطعت الحافلة مسافة 240 كيلومترًا خلال 3 ساعات. توقف المسافرون مرتين للاستراحة. '
           'وصلوا إلى المدينة قبل الظهر. كانت درجة الحرارة 31 درجة مئوية.',
           'تعلّم البرمجة يحتاج إلى صبر وممارسة منتظمة. يبدأ المتعلم عادة بلغة بسيطة، ثم ينتقل إلى مشاريع صغيرة. يساعد حل المسائل اليومية على '
           'ترسيخ المفاهيم. ومع الوقت يصبح قادرًا على بناء برامج كاملة.',
           'فِي عَامِ 1450 اخْتُرِعَتِ الطِّبَاعَةُ بِالحُرُوفِ المُتَحَرِّكَةِ. سَاعَدَ ذَلِكَ عَلَى نَشْرِ الكُتُبِ. وَانْخَفَضَ ثَمَنُ الكِتَابِ كَثِيرًا. فَازْدَادَ عَدَدُ القُرَّاءِ.'],
}


def is_ar(t):
    s = t[:500]
    return sum('؀' <= c <= 'ۿ' for c in s) > 0.3 * max(1, len(s))


def ar_sentences(text):
    return [x.strip() for x in re.findall(r'[^.؟!]+[.؟!]', text) if 3 <= len(x.split()) <= 60]


# ---- new zh tasks
def z_quotes(p, r):
    return (f'把下面的文字放进「」里原样输出。\n\n{p}', f'「{p}」', lambda z: z.startswith('「') and z.endswith('」') and z[1:-1] == p)


def z_json(p, r):
    return (f'把这段文字放进一个只有键 "text" 的 JSON 对象里，只输出 JSON。\n\n{p}', json.dumps({'text': p}, ensure_ascii=False),
            lambda z: json.loads(z) == {'text': p})


# ---- Arabic tasks
def a_nocomma(p, r):
    if '،' not in p and ',' not in p: return None
    y = re.sub(r'\s*[،,]\s*', ' ', p)
    return (f'انسخ النص التالي مع حذف جميع الفواصل.\n\n{p}', y,
            lambda z: '،' not in z and ',' not in z and z.split() == p.replace('،', ' ').replace(',', ' ').split())


def a_endphrase(p, r):
    e = r.choice(AR_END)
    return (f'أعد كتابة النص التالي كما هو، ثم اختم ردك بالعبارة "{e}" ولا تكتب شيئًا بعدها.\n\n{p}', f'{p}\n\n{e}',
            lambda z: z.endswith(e) and z[:len(p)] == p)


def a_bullets(p, r):
    s = ar_sentences(p)
    if len(s) < 3: return None
    k = min(len(s), r.randint(3, 5)); s = s[:k]
    return (f'حوّل أول {k} جمل من النص التالي إلى قائمة من {k} عناصر، يبدأ كل عنصر بـ "* " دون تغيير الجمل.\n\n{p}', '\n'.join('* ' + x for x in s),
            lambda z: len([l for l in z.split('\n') if l.startswith('* ')]) == k and len(z.split('\n')) == k)


def a_paragraphs(p, r):
    s = ar_sentences(p)
    if len(s) < 4: return None
    k = r.randint(2, min(4, len(s)))
    groups = [s[i * len(s) // k:(i + 1) * len(s) // k] for i in range(k)]
    y = f'\n\n{SEP}\n\n'.join(' '.join(g) for g in groups)
    return (f'قسّم النص التالي إلى {k} فقرات بالضبط، وضع سطرًا يحتوي على {SEP} فقط بين كل فقرتين، ولا تغيّر أي كلمة.\n\n{p}', y,
            lambda z: len([q for q in z.split(SEP) if q.strip()]) == k and ' '.join(z.replace(SEP, ' ').split()) == ' '.join(' '.join(s).split()))


def a_wordcount(p, r):
    n = len(p.split())
    return (f'كم عدد الكلمات في النص التالي؟ الكلمة هي ما يفصله فراغ. أجب بالرقم فقط.\n\n{p}', str(n),
            lambda z: z.strip().isdigit() and int(z) == sum(1 for _ in re.finditer(r'\S+', p)))


def a_quotes(p, r):
    return (f'أعد النص التالي محاطًا بعلامتي التنصيص « ».\n\n{p}', f'«{p}»', lambda z: z.startswith('«') and z.endswith('»') and z[1:-1] == p)


def a_json(p, r):
    return (f'ضع هذا النص في كائن JSON بمفتاح واحد هو "text". اكتب JSON فقط.\n\n{p}', json.dumps({'text': p}, ensure_ascii=False),
            lambda z: json.loads(z) == {'text': p})


def a_repeat(p, r):
    s = ar_sentences(p)
    if not s: return None
    q = f'كم عدد الكلمات في الجملة: {s[0]}'
    ans = str(len(s[0].split()))
    return (f'أعد كتابة الطلب التالي حرفيًا أولًا، ثم اكتب الإجابة في سطر جديد.\nالطلب: {q}', f'{q}\n{ans}',
            lambda z: z.split('\n')[0] == q and z.split('\n')[-1] == str(len(re.findall(r'\S+', s[0]))) and len(z.split('\n')) == 2)


def a_strip_diacritics(p, r):
    if not TASHKEEL.search(p): return None
    y = TASHKEEL.sub('', p)
    return (f'اكتب النص التالي بعد حذف جميع علامات التشكيل (الحركات) منه، دون أي تغيير آخر.\n\n{p}', y,
            lambda z: z == ''.join(c for c in p if not (0x64B <= ord(c) <= 0x652 or ord(c) == 0x670)))


def a_to_indic(p, r):
    if not re.search(r'[0-9]', p): return None
    y = p.translate(W2I)
    return (f'أعد كتابة النص التالي مع تحويل كل الأرقام إلى الأرقام العربية المشرقية (٠١٢٣٤٥٦٧٨٩)، دون أي تغيير آخر.\n\n{p}', y,
            lambda z: not re.search(r'[0-9]', z) and z.translate(I2W) == p)


def a_to_western(p, r):
    if not re.search(r'[0-9]', p): return None
    pi = p.translate(W2I)
    return (f'أعد كتابة النص التالي مع تحويل كل الأرقام إلى الأرقام الغربية (0123456789)، دون أي تغيير آخر.\n\n{pi}', p,
            lambda z: not re.search('[٠-٩]', z) and z.translate(W2I) == pi)


EN = list(S0.EN)
ZH = list(S0.ZH) + [z_quotes, z_json]
AR = [a_nocomma, a_endphrase, a_bullets, a_paragraphs, a_wordcount, a_quotes, a_json, a_repeat, a_strip_diacritics, a_to_indic, a_to_western]
ALL = {t.__name__: t for t in EN + ZH + AR}


def make500(p, r, lang=None):
    lang = lang or ('ar' if is_ar(p) else 'zh' if S0.is_zh(p) else 'en')
    tasks = {'en': EN, 'zh': ZH, 'ar': AR}[lang]
    t = r.choice(tasks); seed = r.getrandbits(32)
    out = t(p, random.Random(seed))
    if out is None: return None
    q, y, ok = out
    try:
        if not ok(y): return None
    except Exception:
        return None
    return dict(q=q, a=y, task=dict(name=t.__name__, seed=seed), lang=lang)


def verify500(task, p, reply):
    out = ALL[task['name']](p, random.Random(task['seed']))
    if out is None: return False
    try:
        return bool(out[2](reply))
    except Exception:
        return False


def corrupt(a):
    lines = a.split('\n')
    return '\n'.join(lines[:-1]) if len(lines) > 1 else a + '，, X'


def selftest():
    r = random.Random(3); seen = set(); caught = made = 0
    for i in range(1500):
        lang = ['en', 'zh', 'ar'][i % 3]
        p = r.choice(BUILTIN[lang])
        x = make500(p, r, lang)
        if not x: continue
        made += 1; seen.add(x['task']['name'])
        assert verify500(x['task'], p, x['a']), x
        caught += not verify500(x['task'], p, corrupt(x['a']))
    missing = set(ALL) - seen
    assert not missing, missing
    assert caught == made, (made - caught, 'corrupted replies passed')
    print(f'synth_ifcons500b selftest OK: {len(seen)} task types (ar {len(AR)}), {made} rows verified, all {caught} corrupted replies rejected')


if __name__ == '__main__':
    selftest()
