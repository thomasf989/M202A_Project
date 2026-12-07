"""Single-file offline textured viewer with bundled, licensed JavaScript."""
import base64,json
from pathlib import Path

def data_uri(content,mime='text/javascript'):
    return 'data:'+mime+';base64,'+base64.b64encode(content).decode()

def save_viewer(model,path,pose=None,reference_centers=None):
    assets=Path(__file__).with_name('web');vendor=assets/'vendor'
    modules={
        'three':(vendor/'three.module.js').read_text(),
        'room-utils':(vendor/'utils/BufferGeometryUtils.js').read_text(),
        'room-loader':(vendor/'loaders/GLTFLoader.js').read_text().replace('../utils/BufferGeometryUtils.js','room-utils'),
        'room-orbit':(vendor/'controls/OrbitControls.js').read_text(),
        'room-viewer':(assets/'viewer.js').read_text().replace('./vendor/loaders/GLTFLoader.js','room-loader').replace('./vendor/controls/OrbitControls.js','room-orbit')}
    imports={key:data_uri(value.encode()) for key,value in modules.items()}
    config=dict(model_url=data_uri(Path(model).read_bytes(),'model/gltf-binary'),reference_centers=reference_centers or [])
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Room Locate · Camera pose</title><style>body{margin:0;font:14px system-ui;color:#183b36;background:#f8faf6}header{padding:15px 22px;display:flex;gap:16px;align-items:center;border-bottom:1px solid #d8e1d9}button{padding:8px 12px;color:inherit;background:white;border:1px solid #b7cbbd;border-radius:7px}#scene{height:calc(100vh - 76px)}canvas{display:block;width:100%;height:100%}#status{margin-left:auto;font-size:12px}</style>
<script type="importmap">IMPORT_MAP</script><header><b>Room Locate</b><button id="reset">Reset view</button><button id="focus">Focus camera</button><select id="language" aria-label="Interface language"><option value="en">English</option><option value="zh">中文</option></select><span id="status">Loading model…</span></header><div id="scene"></div>
<script type="module">import {RoomViewer} from 'room-viewer';
const viewer=new RoomViewer(document.getElementById('scene'));
let ready=false,failure='';
function language(){const zh=document.getElementById('language').value==='zh';document.documentElement.lang=zh?'zh-CN':'en';
document.title=zh?'Room Locate · 三维定位结果':'Room Locate · Camera pose';
document.getElementById('reset').textContent=zh?'重置视角':'Reset view';document.getElementById('focus').textContent=zh?'查看拍照位置':'Focus camera';
document.getElementById('status').textContent=failure||(ready?(zh?'拖动旋转 · 滚轮缩放':'Drag to rotate · Scroll to zoom'):(zh?'正在加载模型…':'Loading model…'));}
document.getElementById('language').onchange=language;language();
viewer.load(VIEWER_CONFIG).then(()=>{viewer.setPose(POSE);ready=true;language();}).catch(e=>{failure=e.message;language();});
document.getElementById('reset').onclick=()=>viewer.reset();document.getElementById('focus').onclick=()=>viewer.focus();</script></html>'''
    # Resolve the pose before inserting binary/module data, which can happen to
    # contain the same four-letter token in base64 form.
    html=html.replace('POSE',json.dumps(pose)).replace('VIEWER_CONFIG',json.dumps(config)).replace('IMPORT_MAP',json.dumps({'imports':imports}))
    html+='\n<!-- Bundled Three.js 0.160.1 license:\n'+(vendor/'LICENSE.txt').read_text()+'\n-->\n'
    Path(path).write_text(html,encoding='utf-8')
