import sys, io, inspect
sys.path.insert(0, r'F:\DSH工作区\推理引擎\tools')
import gguf_parse as gp

buf = []
buf.append('GgufFile: ' + str(gp.GgufFile))
try:
    buf.append('signature: ' + str(inspect.signature(gp.GgufFile.__init__)))
except Exception as e:
    buf.append('sig err: ' + str(e))
buf.append('attrs: ' + str([a for a in dir(gp.GgufFile) if not a.startswith('_')]))
buf.append('parse_header sig: ' + str(inspect.signature(gp.parse_header)))
buf.append('TensorInfo fields: ' + str([f for f in dir(gp.TensorInfo) if not f.startswith('_')]))

io.open(r'F:\DSH工作区\推理引擎\docs\_ced_api.txt', 'w', encoding='utf-8').write('\n'.join(buf))
print('ok')
