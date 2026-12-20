"""检查 UD 第 5 分片是否含 engram 张量；检查 GSQ/UD 是否有独立的 output.weight。"""
import io, sys, glob, os
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

OUT = r'F:\DSH工作区\推理引擎\docs\_engram_check.txt'
buf = []

def scan(pattern, label):
    buf.append(f'=== {label} ===')
    for f in sorted(glob.glob(pattern)):
        try:
            gf = gp.parse_header(f)
        except Exception as e:
            buf.append(f'  {os.path.basename(f)}: 解析失败 {e}')
            continue
        names = [t.name for t in gf.tensors]
        eng = [n for n in names if 'engram' in n.lower()]
        total = sum(t.n_bytes for t in gf.tensors) / 1e9
        buf.append(f'  {os.path.basename(f)}')
        buf.append(f'    张量 {len(names)}  数据 {total:.1f} GB')
        if eng:
            buf.append(f'    engram 张量 {len(eng)} 个:')
            for n in eng[:8]:
                t = next(x for x in gf.tensors if x.name == n)
                buf.append(f'      {n:44s} {t.type_name:8s} {t.n_bytes/1e9:.2f} GB')
        # head
        for nm in ('output.weight', 'token_embd.weight'):
            for t in gf.tensors:
                if t.name == nm:
                    buf.append(f'    {nm:20s} {t.type_name:8s} {t.n_bytes/1e9:.2f} GB')
    buf.append('')

scan(r'E:\dsv41\ud-iq1s\*.gguf', 'UD-IQ1_S（5 分片）')
scan(r'D:\dsv41-gsq\*.gguf', 'GSQ-RCO（4 分片）')

io.open(OUT, 'w', encoding='utf-8').write('\n'.join(buf))
print('\n'.join(buf))
