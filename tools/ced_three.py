import re, os

def parse(p):
    if not os.path.exists(p):
        return None
    t = open(p, encoding='utf-8', errors='ignore').read()
    m = re.search(r'head8=([-\d.eE+ ]+)', t)
    l = re.search(r'l2=([\d.eE+]+) argmax=(-?\d+)', t)
    if not m or not l:
        return None
    return [float(x) for x in m.group(1).split()], l.group(1), l.group(2)

logs = [('A 批量', r'C:\Users\Bge\AppData\Local\Temp\ced_A.log'),
        ('B 7+1 ', r'C:\Users\Bge\AppData\Local\Temp\ced_B.log'),
        ('C 逐token', r'C:\Users\Bge\AppData\Local\Temp\ced_C.log')]

# bash 的 /tmp 对应 Windows 的 %LOCALAPPDATA%\Temp
got = {}
for name, p in logs:
    r = parse(p)
    if r is None:
        # 退回到 git-bash 的 /tmp 映射
        alt = p.replace(r'C:\Users\Bge\AppData\Local\Temp', r'C:\Users\Bge\AppData\Local\Temp')
        r = parse(alt)
    got[name] = r

for name, r in got.items():
    if r is None:
        print(f'  {name}: 缺失')
    else:
        print(f'  {name}: l2={r[1]} argmax={r[2]}')

def diff(a, b):
    ra, rb = got.get(a), got.get(b)
    if not ra or not rb:
        return None
    d = max(abs(x - y) for x, y in zip(ra[0], rb[0]))
    scale = max(abs(x) for x in ra[0]) or 1.0
    return d, d / scale

for a, b in (('A 批量', 'C 逐token'), ('A 批量', 'B 7+1 '), ('B 7+1 ', 'C 逐token')):
    r = diff(a, b)
    if r:
        print(f'  {a} vs {b}: max|Δ|={r[0]:.6e}  相对={r[1]:.3e}')
    else:
        print(f'  {a} vs {b}: 数据缺失')
