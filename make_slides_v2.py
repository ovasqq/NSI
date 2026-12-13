"""Regenerate the 6 new NSI slides in the exact style of the existing deck
(white bg, black left-aligned title, grey author box top-right, Arial body)."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BLACK = RGBColor(0x00, 0x00, 0x00)
DARK = RGBColor(0x33, 0x33, 0x33)
GREY_FILL = RGBColor(0xF2, 0xF2, 0xF2)
GREY_BORDER = RGBColor(0xBF, 0xBF, 0xBF)
BLUE = RGBColor(0x11, 0x55, 0xCC)
FONT = "Arial"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def add_author(slide):
    rect = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(9.6), Inches(0.05), Inches(3.6), Inches(0.72))
    rect.fill.solid(); rect.fill.fore_color.rgb = GREY_FILL
    rect.line.color.rgb = GREY_BORDER; rect.line.width = Pt(1)
    rect.shadow.inherit = False
    tf = rect.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(["Ермаков Артём", "Дмитриевич"]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = line
        r.font.size = Pt(16); r.font.name = FONT; r.font.color.rgb = DARK

def add_title(slide, text, size=32):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.35), Inches(8.9), Inches(0.95))
    p = box.text_frame.paragraphs[0]
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.name = FONT; r.font.color.rgb = BLACK

def add_body(slide, items, top=1.4, height=5.4, size=20):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(top), Inches(12.2), Inches(height))
    tf = box.text_frame; tf.word_wrap = True
    first = True
    for txt, lvl in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = txt
        p.level = lvl
        p.space_after = Pt(8)
        for r in p.runs:
            r.font.size = Pt(size - 2 * lvl)
            r.font.name = FONT
            r.font.color.rgb = DARK

def add_table(slide, rows, left, top, col_w, size=12):
    n_rows, n_cols = len(rows), len(rows[0])
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top),
                                       Inches(sum(col_w)), Inches(0.32 * n_rows))
    tbl = tbl_shape.table
    for i, w in enumerate(col_w):
        tbl.columns[i].width = Inches(w)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.text = str(val)
            cell.margin_top = Emu(0); cell.margin_bottom = Emu(0)
            cell.margin_left = Emu(40000); cell.margin_right = Emu(40000)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.size = Pt(size); r.font.name = FONT
                    r.font.color.rgb = BLACK
                    r.font.bold = (ri == 0)
            cell.fill.solid()
            cell.fill.fore_color.rgb = GREY_FILL if ri == 0 else RGBColor(0xFF, 0xFF, 0xFF)
    # thin borders
    for ri in range(n_rows + 1):
        for ci in range(n_cols + 1):
            pass

# ===================================================== 1. Oracle
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Идея 1: потолок правила p/c (оракул)")
add_body(s, [
    ("Опробовано с прошлого слайда: ранжирование кандидатов по правилу p/c (Simon–Kadane).", 0),
    ("Проверили с ИСТИННЫМИ p и c (полный перебор на малых запросах) — это потолок любой модели.", 0),
], top=1.4, height=1.2, size=19)
add_table(s, [
    ["8 dense (56 запросов)", "база", "NeuGN", "oracle_p", "oracle_1c", "oracle_pc"],
    ["медиана FMS", "14.5", "8.0", "8.0", "39.0", "8.0"],
], left=1.0, top=2.9, col_w=[3.6, 1.5, 1.5, 1.5, 1.5, 1.6])
add_body(s, [
    ("oracle_pc ≈ NeuGN → потолок уже достигнут; c ничего не добавляет (oracle_p ≈ oracle_pc).", 0),
    ("«Только 1/c» хуже базы — маленькое поддерево обычно и есть тупик.", 0),
    ("Разметка полным перебором не масштабируется: 44–73% запросов не перебираются уже на |Q| = 8.", 0),
], top=4.1, height=3.1, size=18)

# ===================================================== 2. phi
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Замер φ: дешёвые оси насыщены")
add_body(s, [
    ("Порядок вершин φ меняет дерево поиска (в отличие от порядка кандидатов). Есть ли запас у GQL?", 0),
    ("Сравнили размер дерева: GQL vs RI vs случайные перестановки (Hamster, |Q| = 8 и 10).", 0),
], top=1.4, height=1.2, size=19)
add_table(s, [
    ["конфигурация", "RI / GQL", "случайный / GQL", "запас?"],
    ["8 dense", "1.27", "1.76", "мал"],
    ["8 sparse", "1.11", "4.77", "мал"],
    ["10 dense", "1.20", "2.81", "мал"],
], left=1.0, top=2.9, col_w=[3.0, 2.0, 2.6, 2.2])
add_body(s, [
    ("GQL почти оптимален: RI хуже на 11–27%, случайный — в 1.8–4.8×; остаточный запас ~10%.", 0),
    ("Итог: и порядок кандидатов (потолок = NeuGN), и φ (GQL почти оптимален) на малых запросах насыщены.", 0),
    ("→ единственный ортогональный рычаг — индуктивность (идея 2).", 0),
], top=4.1, height=3.1, size=18)

# ===================================================== 3. Inductive model
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Идея 2: индуктивный кандидат-скоринг")
add_table(s, [
    ["Hamster (медиана FMS)", "база", "NeuGN", "индуктивная"],
    ["16 dense", "230", "25", "110"],
    ["20 dense", "804", "346", "1 415"],
    ["24 dense", "5 714", "1 530", "2 966"],
    ["24 sparse", "1 243", "1 024", "853"],
], left=1.5, top=1.35, col_w=[3.8, 1.9, 1.9, 2.1])
add_table(s, [
    ["аспект", "NeuGN", "наша модель"],
    ["вход вершины", "ID, таблица |V(G)| × d", "признаки: метка, степень, NLF"],
    ["выход", "softmax по всем V(G)", "билинейный балл sᵀWf(v)"],
    ["цель обучения", "P(истинная вершина)", "log(1 + число вложений), MSE"],
    ["параметры от G", "есть (ID + выход)", "нет (только признаки)"],
    ["перенос", "переобучение на G", "без обучения на новом графе"],
], left=0.9, top=3.6, col_w=[2.3, 4.2, 5.0], size=12)
add_body(s, [
    ("Бьёт базу, но отстаёт от NeuGN в 2–4×.", 0),
], top=6.3, height=1.1, size=17)

# ===================================================== 4. Why lag: features
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Почему отстаёт: признаки, а не лосс/глубина", size=27)
add_body(s, [
    ("Гипотеза «глубина»: индуктивный работает на 0–2, NeuGN — на 0–9. Проверили NeuGN на той же глубине.", 0),
], top=1.55, height=0.9, size=19)
add_table(s, [
    ["dense", "база", "NeuGN@10", "NeuGN@3", "инд.@3"],
    ["16", "230", "25", "64", "117"],
    ["20", "804", "346", "554", "976"],
    ["24", "5 714", "1 530", "1 036", "4 306"],
], left=1.0, top=2.6, col_w=[1.6, 1.6, 2.0, 2.0, 1.8])
add_body(s, [
    ("Даже на глубине 0–2 NeuGN лучше (64 против 117) → глубина не причина.", 0),
    ("Смена функции потерь (BCE — бинарная классификация «есть/нет решение» → регрессия cardinality) и |C(u)| — малый эффект.", 0),
    ("Вывод: разрыв — это признаки (точные ID против грубых), а не лосс и не глубина.", 0),
], top=4.6, height=2.8, size=17)

# ===================================================== 5. Transfer
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Перенос на другие графы")
add_body(s, [
    ("rewired: те же 16 меток и степени, но 91% рёбер перемешано. LastFM (18 меток) несовместим по словарю.", 0),
], top=1.4, height=0.9, size=19)
add_table(s, [
    ["rewired dense", "база", "NeuGN", "инд. BCE", "инд. card"],
    ["16", "1 418", "932", "1 674", "2 126"],
    ["20", "30 638", "17 152", "27 352", "25 030"],
    ["24", "65 588", "59 903", "146 374", "53 568"],
], left=1.0, top=2.4, col_w=[2.4, 1.8, 1.9, 2.0, 2.1])
add_body(s, [
    ("NLF (доля соседей каждой метки) зависит от рёбер: при rewiring соседи меняются, NLF меняется → правило «NLF → решение» ломается.", 0),
    ("cardinality устойчивее на жёстких (24: 53 568 против базы 65 588), но хуже на лёгких.", 0),
    ("Вывод: индуктивность ≠ переносимость; переносимы только вершинно-интринсичные признаки.", 0),
], top=4.4, height=2.8, size=17)

# ===================================================== 6. Next ideas
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Что стоит попробовать")
add_body(s, [
    ("1. GNN-PE / LIVE-эмбеддинги вершин (обученные, индуктивные, с доминированием) как признаки.", 0),
    ("   Единственный путь сузить разрыв с NeuGN, оставаясь переносимым (LIVE: монотонность по построению).", 1),
    ("2. Solution-biased search (Glasgow): стохастическая сортировка ∝ softmax(score/τ) + рестарты.", 0),
    ("   Робастнее жёсткой argmax-сортировки; лечит провал на 20 dense (жёсткая сортировка хуже базы).", 1),
    ("3. Вершинно-интринсичные признаки (метка, степень, частота метки) вместо NLF — для переноса.", 0),
    ("4. Сохранить разметку + статистика по глубинам (pos_rate 0.68/0.72/0.87) — для чистых абляций.", 0),
], top=1.5, height=5.6, size=19)

# ===================================================== 7. Setup: feature redesign
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Эксперимент: убрать NLF, добавить переносимые признаки", size=26)
add_body(s, [
    ("NLF «протухает» при rewiring (выученная связь «NLF → решение» ломается) — убрали его из признаков модели; в фильтре он остался, там он корректен как необходимое условие.", 0),
    ("Добавили training-free признаки (считаются из графа и фильтра, без обучения на графе):", 0),
    ("logdeg(v) — степень вершины;", 1),
    ("degree_ratio = log(deg(v)/deg(u)) — запас по степени кандидата относительно вершины запроса;", 1),
    ("degree_rank — доля кандидатов с degree ≤ deg(v);", 1),
    ("lookahead = |C_M(φ(i+1))| при выборе v — ветвление следующего шага (1-шаговый аналог «c» из p/c).", 1),
    ("Обучение — на Hamster; замер — small_hamster (домашний) и small_rewired (перенос).", 0),
], top=1.25, height=6.0, size=16)

# ===================================================== 8. Result: transfer
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Результат: zero-shot ≈ трансдуктивный", size=26)
add_table(s, [
    ["граф (500 вершин)", "размер", "base", "NLF", "new", "NeuGN (на rew)"],
    ["Hamster-подграф", "8", "12", "8.0", "8", "8"],
    ["", "12", "28", "17.5", "17", "18"],
    ["", "16", "145", "111.5", "104", "92"],
    ["rewired", "8", "8", "9.0", "8", "8"],
    ["", "12", "30", "20.5", "13", "20"],
    ["", "16", "368", "354.5", "76", "92"],
], left=1.2, top=1.4, col_w=[2.8, 1.1, 1.2, 1.2, 1.2, 2.2], size=12)
add_body(s, [
    ("new (zero-shot, обучен на полном Hamster 2421) на rewired обгоняет NeuGN, обученный прямо на этом графе: 13 vs 20, 76 vs 92.", 0),
    ("На Hamster-подграфе они равны (17 vs 18, 104 vs 92).", 0),
    ("Поправка: NeuGN обучен на 500 вершинах, new — на 2421. Честное сравнение «на равных» — полный масштаб (оба на 2421).", 0),
    ("NLF (старая модель) на rewired почти не переносится (354.5).", 0),
], top=4.6, height=2.8, size=16)


# ===================================================== 9. New structure: NeuGN breaks
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Hamster vs synthetic: NeuGN ломается, мы — нет", size=24)
add_table(s, [
    ["граф (2421)", "размер", "base", "NeuGN", "new"],
    ["Hamster", "8", "14.5", "8", "8"],
    ["", "10", "29", "10", "11"],
    ["", "12", "56.5", "14", "20.5"],
    ["synthetic", "8", "20.5", "59.5", "20"],
    ["", "10", "29.5", "106", "30.5"],
    ["", "12", "79", "260", "66"],
], left=1.1, top=1.4, col_w=[2.8, 1.4, 1.5, 1.6, 1.5], size=13)
add_body(s, [
    ("Hamster (обучение): NeuGN лучше — ID-эмбеддинги «узнают» вершины.", 0),
    ("synthetic (новая структура, те же 2421 id и 16 меток): NeuGN в 3–3.5× хуже base — эмбеддинги кодируют роль вершины в Hamster и обманывают.", 0),
    ("new (zero-shot) — = base на обоих, на synthetic 12 лучше (66 vs 79).", 0),
    ("Вывод: NeuGN переносится только на ту же структуру; feature-based модель устойчива.", 0),
], top=4.4, height=2.8, size=16)


# ===================================================== 10. Related work
s = prs.slides.add_slide(BLANK); add_author(s)
add_title(s, "Related work: гибридные методы и перенос", size=26)
add_table(s, [
    ["метод", "exact", "learned", "zero-shot"],
    ["NeuGN (AAAI'26)", "да", "порядок", "нет (ID)"],
    ["NeuSO (SIGMOD'25)", "да", "φ, признаки", "частично"],
    ["GNN-AE (2025)", "да", "индекс", "нет"],
    ["GNN-PE / LIVE", "да", "фильтр", "нет"],
    ["NC-Iso (TKDE'25)", "нет*", "да", "да"],
    ["наша", "да", "порядок", "да"],
], left=1.2, top=1.4, col_w=[3.0, 1.4, 1.8, 1.8], size=12)
add_body(s, [
    ("*NC-Iso — containment/retrieval, не точное перечисление.", 0),
    ("Гибридные точные (GNN-AE) строят индекс/эмбеддинги под конкретный G → per-graph.", 0),
    ("Ближе всех к нам: NeuSO (признаки без ID, но это порядок вершин φ) и NC-Iso (но approximate).", 0),
    ("Точного гибрида «exact enumeration + learned candidate ordering + zero-shot перенос» в литературе нет.", 0),
], top=4.0, height=3.0, size=16)

prs.save("NSI_Project_slides_new.pptx")
print("saved, slides:", len(prs.slides))
