import io

p = r'F:\DSH工作区\推理引擎\docs\ppl-zh.txt.ids'
ids = [int(x) for x in io.open(p, encoding='utf-8').read().split()]
print(f'id 个数: {len(ids)}')
print(f'min={min(ids)}  max={max(ids)}  vocab_size=129280')
bad = [i for i in ids if i < 0 or i >= 129280]
print(f'越界 id: {len(bad)}  {bad[:10]}')

# 特殊 token 范围检查：128799 = noise, 129264 = image, 128815+ ?
spec = [i for i in ids if i >= 128000]
print(f'>=128000 的特殊 token 出现 {len(spec)} 次: {spec[:20]}')

# 重复率：真实文本应低
from collections import Counter
c = Counter(ids)
print(f'唯一 id: {len(c)}  最高频: {c.most_common(5)}')

# 文本字节数与 id 数的比
raw = io.open(r'F:\DSH工作区\推理引擎\docs\ppl-zh.txt', 'rb').read()
try:
    txt = raw.decode('utf-8')
    print(f'文本: {len(raw)} 字节, {len(txt)} 字符, -> {len(ids)} token '
          f'({len(ids)/max(1,len(txt)):.2f} token/字符)')
    print('开头 40 字:', txt[:40])
except Exception as e:
    print('utf-8 解码失败', e)
