import sys, os
pdf = r'E:\dsv41\docs\DeepSeek_V41_Tech_Report.pdf'
print('file exists:', os.path.exists(pdf), os.path.getsize(pdf) if os.path.exists(pdf) else 0, 'bytes')

text = None
for mod in ('pypdf', 'PyPDF2', 'pdfminer.high_level', 'fitz'):
    try:
        if mod == 'pypdf':
            from pypdf import PdfReader
            r = PdfReader(pdf)
            text = '\n'.join((p.extract_text() or '') for p in r.pages)
        elif mod == 'PyPDF2':
            import PyPDF2
            r = PyPDF2.PdfReader(pdf)
            text = '\n'.join((p.extract_text() or '') for p in r.pages)
        elif mod == 'pdfminer.high_level':
            from pdfminer.high_level import extract_text
            text = extract_text(pdf)
        else:
            import fitz
            d = fitz.open(pdf)
            text = '\n'.join(pg.get_text() for pg in d)
        print('extracted with', mod, len(text), 'chars')
        break
    except Exception as e:
        print(f'  {mod}: {type(e).__name__}: {e}')

if text:
    out = r'F:\DSH工作区\推理引擎\docs\_techreport.txt'
    open(out, 'w', encoding='utf-8').write(text)
    print('saved to', out)
    # 找关键词
    low = text.lower()
    for kw in ('prefill', 'kv cache', 'kv-cache', '20 layers', 'half', 'asymmetric', 'decode'):
        idx = low.find(kw.lower())
        print(f'  {kw:12s} first at {idx}')
