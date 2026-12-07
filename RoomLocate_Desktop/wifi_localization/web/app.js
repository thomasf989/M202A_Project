'use strict';
const $ = id => document.getElementById(id);
const state = {previewRotation:0,samples:[],sampleLimit:48,batchPhotoIndex:0,file:null,depthFile:null,confidenceFile:null, ready:false, busy:false, scene:null, drawn:false, loadingScene:false, result:null, objectUrl:null, cameraModeInitialized:false, currentRoom:null, managing:false, uploading:false, pendingRoom:null, statusTimer:null, statusEpoch:0, rooms:[], managementBusy:false, managedRoom:null, seven:false, batchSupported:false, testFile:null, roomFiles:{model:null,references:null}, roomNameEdited:false, evaluationJob:null, viewer:null, viewerConfig:null, evaluationId:null, evaluationResult:null, recalcGeneration:0, recalcTimer:null, recalcChain:Promise.resolve()};
function error(message){$('errorMessage').textContent=message;$('errorMessage').hidden=!message;}
function controls(){
  $('surveyStart').disabled=!state.ready||state.busy||state.uploading||!$('surveyFolder').files?.length;
  $('surveyFolder').disabled=state.busy||state.uploading;
  $('testDropzone').setAttribute('aria-disabled',String(state.busy||state.uploading));
  $('localizeButton').disabled=!state.ready||!state.file||state.busy;
  $('sampleButton').disabled=!state.ready||state.busy;
  $('dropzone').disabled=state.busy;$('photoInput').disabled=state.busy;
  for(const id of ['depthInput','confidenceInput','depthUnits','removeDepth','chooseConfidence'])$(id).disabled=state.busy;
  $('depthDropzone').setAttribute('aria-disabled',String(state.busy));
  $('cameraMode').disabled=state.busy;$('importCalibration').disabled=state.busy;
  $('localizeLabel').textContent=state.busy?'正在定位…':'定位这张照片';
  $('roomSelect').disabled=state.busy||state.uploading;$('addRoom').disabled=state.busy||state.uploading;
  const room=state.rooms.find(r=>r.id===state.currentRoom);
  $('renameRoom').disabled=!room||state.managementBusy;
  $('deleteRoom').disabled=!room||state.busy||state.uploading||state.managementBusy||['importing','building','loading','starting','coloring'].includes(room.phase);
  $('startEvaluation').disabled=!state.ready||!state.batchSupported||!state.managing||!state.testFile||state.busy||state.uploading;
  for(const id of ['testSequenceInput','evaluationCount','positionThreshold','rotationThreshold','evaluationUseDepth'])$(id).disabled=state.busy||state.uploading;
}
async function api(url, options={}){
  const response=await fetch(url,options);
  const data=await response.json();
  if(!response.ok)throw new Error(data.error||'处理失败，请重试。');
  return data;
}
function progress(text,value){
  $('progressWrap').hidden=false;$('progressText').textContent=text;
  $('progressBar').style.width=`${Math.max(3,Math.min(100,value*100))}%`;
}
async function drawScene(){
  if(!state.scene||!window.RoomViewer)return;
  const config=state.scene;
  if(!state.viewer)state.viewer=new window.RoomViewer($('scene'));
  if(state.viewerConfig!==config){
    state.viewerConfig=config;
    await state.viewer.load({...config,show_references:$('showReferences').checked});
  }
  if(config!==state.scene)return;
  state.viewer.setOpacity(Number($('opacity').value));
  state.viewer.setSurvey?.(state.surveyRows || [], $('surveyVisible').checked);
  state.viewer.setReferences($('showReferences').checked);
  state.viewer.setPose(state.result?.success?state.result.pose:null);
  state.drawn=true;$('sceneLoading').hidden=true;
}
window.addEventListener('room-viewer-ready',()=>drawScene().catch(e=>error(`三维视图加载失败：${e.message}`)));
function resetRoom(id){
  $('go2Legend').hidden=true;$('go2Visible').checked=true;
  resetSurvey();
  clearTimeout(state.recalcTimer);state.recalcGeneration++;state.evaluationId=null;state.evaluationResult=null;
  setThresholdStatus();
  $('opacity').value='1';state.currentRoom=id;state.scene=null;state.result=null;state.drawn=false;state.file=null;state.ready=false;
  state.cameraModeInitialized=false;state.loadingScene=false;
  state.testFile=null;state.batchSupported=false;$('testSequenceInput').value='';$('testSequenceName').textContent='未选择文件 · 最大 4 GB';
  $('evaluationResults').hidden=true;$('evaluationProgress').hidden=true;$('evaluationError').hidden=true;
  if(state.objectUrl)URL.revokeObjectURL(state.objectUrl);state.objectUrl=null;
  state.viewer?.clear();state.viewerConfig=null;
  $('resultCard').hidden=true;$('focusView').disabled=true;$('sceneLoading').hidden=false;
  $('photoPreview').hidden=true;$('dropPrompt').hidden=false;$('changePhoto').hidden=true;
  clearQueryDepth();resetPreviewRotation();$('sampleDialog').close();$('batchPhotoDialog').close();state.samples=[];
  $('photoInput').value='';$('filename').textContent='尚未选择照片';$('fileSize').textContent='';
  $('calibrationStatus').textContent='';$('cameraMode').value='auto';error('');controls();
}
async function loadRooms(){
  try{
    const value=await api('/api/rooms');state.rooms=value.rooms;state.managing=true;$('roomToolbar').hidden=false;
    const rows=value.rooms.map(r=>({id:r.id,label:`${r.name}${r.ready?'':r.phase==='error'?I18n.t(' · 准备失败'):r.phase==='importing'||r.phase==='building'?I18n.t(' · 准备中'):''}`}));
    const key=JSON.stringify(rows);
    if($('roomSelect').dataset.key!==key){
      $('roomSelect').replaceChildren(...(rows.length?rows.map(r=>new Option(r.label,r.id)):[new Option(I18n.t('还没有房间'),'')]));
      $('roomSelect').dataset.key=key;
    }
    $('roomSelect').value=value.active||'';
    controls();
  }catch(e){if(!state.managing)$('roomToolbar').hidden=true;}
}
async function status(){
  clearTimeout(state.statusTimer);const epoch=state.statusEpoch;
  try{
    const value=await api('/api/status');if(epoch!==state.statusEpoch)return;
    const id=value.room_id|| (value.phase==='empty'?'empty':'single');
    if(state.currentRoom!==id)resetRoom(id);
    state.ready=value.ready && value.localization_available!==false;
    if(value.app_version){$('appVersion').textContent=value.app_version;document.title=`Room Locate · ${value.app_version}`;}
    const empty=value.phase==='empty';
    $('roomStatus').textContent=value.ready?'房间已就绪':empty?'添加你的第一个房间':value.phase==='error'?'房间准备失败':'正在准备房间';
    $('roomDetail').textContent=value.ready?`${value.references} 张参考照片 · 可开始定位`:value.message;
    $('statusDot').className=`status-dot ${value.ready?'ready':value.phase==='error'?'error':''}`;
    $('savedOption').disabled=!value.has_calibration;
    const seven=value.dataset_format==='7-scenes';state.seven=seven;$('datasetOption').disabled=!seven;
    state.batchSupported=value.batch_evaluation_supported??['7-scenes','polycam'].includes(value.dataset_format);
    $('evaluationAvailability').textContent=state.batchSupported?'测试照片仅用于评估，不加入当前房间的参考库。':'请先选择 7-Scenes 或 Polycam 房间，再上传对应的测试 ZIP。';
    $('roomName').textContent=empty?I18n.t('尚未选择房间'):value.scene_name||I18n.t('你的房间');
    $('sampleButton').textContent='选择示例照片 →';
    if(seven&&value.ready)$('roomDetail').textContent=`${value.references} 张参考照片 · ${value.test_frames} 张测试照片`;
    if(value.has_calibration)$('calibrationStatus').textContent=`已保存参数：${value.calibration_size.join(' × ')} 像素`;
    if(!state.cameraModeInitialized&&value.ready){
      $('cameraMode').value=seven?'dataset':value.has_calibration?'saved':'auto';
      $('cameraMode').dispatchEvent(new Event('change'));state.cameraModeInitialized=true;
    }
    if(value.dataset_format==='go2'&&value.ready)$('roomDetail').textContent=value.localization_available===false?value.message:'Go2 点云与 Wi-Fi 已就绪 · 参考相机参数按前向安装估算';
    const depthMap=value.geometry?.depth;
    $('referenceDepthInfo').hidden=!value.ready;
    $('referenceDepthInfo').textContent=depthMap?.used_references?`参考深度：${depthMap.used_references} 张，融合 ${depthMap.fused_features} 个点，补充 ${depthMap.added_features} 个点。`:'当前地图使用照片多视图几何，没有可用且通过验证的参考深度。';
    controls();
    $('sceneLoading').querySelector('b').textContent=empty?'先建立房间参考库':'正在加载房间模型';
    $('sceneLoading').querySelector('small').textContent=empty?'点击上方“添加房间”，上传 GLB 和参考数据':'房间准备好后就可以开始定位';
    $('sceneLoading').querySelector('.spinner').hidden=empty;
    if(!empty&&!state.scene&&!state.loadingScene){
      state.loadingScene=true;const room=state.currentRoom;
      try{const scene=await api('/api/scene');if(room===state.currentRoom){state.scene=scene;showGo2Legend(scene);await drawScene();}}
      catch(e){if(value.ready){$('sceneLoading').querySelector('b').textContent='三维视图暂不可用';$('sceneLoading').querySelector('small').textContent='仍可定位并下载 GLB；请使用支持 WebGL 的浏览器';}}
      finally{state.loadingScene=false;}
    }
    if(!value.ready&&!empty&&value.phase!=='error')progress(value.message,value.progress||0);
    else if(value.phase==='error'){error(value.message);$('progressWrap').hidden=true;}
    else if(!state.busy)$('progressWrap').hidden=true;
    if(state.managing)await loadRooms();
  }catch(e){error('无法连接程序，请保持终端运行后刷新页面。');state.ready=false;controls();}
  finally{state.statusTimer=setTimeout(status,1600);}
}

function showPhoto(url){
  $('previewTools').hidden=false;$('photoPreview').src=url;$('photoPreview').hidden=false;$('dropPrompt').hidden=true;$('changePhoto').hidden=false;
}
async function selectFile(file){
  if(!file||state.busy)return;
  if(file.size>40*1024*1024){error('照片超过 40 MB，请先导出为较小的 JPG。');return;}
  if(!/\.(jpe?g|png|heic|heif)$/i.test(file.name)){error('请选择 JPG、PNG 或 HEIC 照片。');return;}
  clearQueryDepth();resetPreviewRotation();state.file=file;state.result=null;
  if(state.objectUrl)URL.revokeObjectURL(state.objectUrl);
  state.objectUrl=URL.createObjectURL(file);showPhoto(state.objectUrl);
  $('filename').textContent=file.name;$('fileSize').textContent=`${(file.size/1024/1024).toFixed(1)} MB`;
  $('resultCard').hidden=true;$('focusView').disabled=true;
  error('');controls();await drawScene();
}
$('photoPreview').addEventListener('error',()=>{
  $('photoPreview').hidden=true;$('dropPrompt').hidden=false;
  $('dropPrompt').querySelector('strong').textContent='照片已选中';
  $('dropPrompt').querySelector('small').textContent='定位时会自动生成照片预览';
});
$('dropzone').addEventListener('click',()=>$('photoInput').click());
$('photoInput').addEventListener('change',event=>selectFile(event.target.files[0]));
for(const type of ['dragenter','dragover'])$('dropzone').addEventListener(type,event=>{
  event.preventDefault();if(!state.busy)$('dropzone').classList.add('dragging');
});
for(const type of ['dragleave','drop'])$('dropzone').addEventListener(type,event=>{
  event.preventDefault();$('dropzone').classList.remove('dragging');
});
$('dropzone').addEventListener('drop',event=>selectFile(event.dataTransfer.files[0]));
// Keep a file dropped just outside the target from navigating away from the app.
window.addEventListener('dragover',event=>event.preventDefault());
window.addEventListener('drop',event=>event.preventDefault());
async function begin(sample=false,sampleId=null){
  if(state.busy||!state.ready||(!sample&&!state.file))return;
  state.busy=true;state.result=null;error('');controls();
  $('resultCard').hidden=true;$('focusView').disabled=true;progress('正在提交照片…',.02);
  try{
    let job;
    if(sample){
      clearQueryDepth();resetPreviewRotation();state.file=null;controls();
      $('filename').textContent='示例照片';$('fileSize').textContent=$('cameraMode').value==='dataset'?'独立测试序列':'扫描内示例';
      job=await api('/api/sample',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sample_id:sampleId})});
    }else{
      const form=new FormData();form.append('image',state.file,state.file.name);form.append('mode',$('cameraMode').value);
      if(state.depthFile){form.append('depth',state.depthFile,state.depthFile.name);form.append('depth_scale',$('depthUnits').value);if(state.confidenceFile)form.append('confidence',state.confidenceFile,state.confidenceFile.name);}
      job=await api('/api/localize',{method:'POST',body:form});
    }
    await drawScene();poll(job.id);
  }catch(e){state.busy=false;controls();error(e.message);$('progressWrap').hidden=true;}
}
async function poll(id){
  try{
    const job=await api(`/api/jobs/${id}`);progress(job.message,job.progress);
    if(job.preview_url)showPhoto(job.preview_url);
    if(job.status==='done'){
      state.busy=false;state.result=job.result;controls();$('progressWrap').hidden=true;
      $('filename').textContent=job.filename;showResult(job.result);await drawScene();
    }else if(job.status==='error'){
      state.busy=false;controls();$('progressWrap').hidden=true;error(job.message);
    }else setTimeout(()=>poll(id),200);
  }catch(e){state.busy=false;controls();error(e.message);$('progressWrap').hidden=true;}
}
function showResult(result){
  const depth=result.query_depth;
  $('depthNote').hidden=!depth?.provided;
  const depthReasons={camera_calibration_required:'请导入对应的相机标定',unregistered_7scenes_depth:'原始深度尚未与彩色照片配准',too_few_consistent_depth_samples:'可靠深度点不足',depth_disagrees_with_visual_geometry:'深度与照片几何结果不一致',no_verified_visual_pose:'照片尚未得到可靠位姿',too_few_visual_inliers:'视觉匹配点不足',too_few_validation_samples:'有效深度覆盖不足'};
  $('depthNote').textContent=depth?.used?(depth.refinement_accepted?'已使用深度约束优化位置。':'已检查深度，保留照片定位结果。'):'深度未参与定位：'+(depthReasons[depth?.reason]||depth?.reason||'没有可用深度');
  $('resultCard').hidden=false;$('successContent').hidden=!result.success;$('failureContent').hidden=result.success;
  $('resultTitle').textContent=result.success?'找到拍照位置':'暂时无法定位';
  $('successIcon').hidden=!result.success;
  $('focusView').disabled=!result.success;
  if(!result.success){
    const reasons={insufficient_geometric_support:'匹配点数量或分布不足',pnp_ransac_failed:'几何位置计算未通过检查',
      too_few_2d_3d_correspondences:'有效三维匹配点过少',no_valid_depth_matches:'没有可用的深度匹配点'};
    $('failureReason').textContent=reasons[result.reason]||result.reason;
    $('failureStats').textContent=`检测特征：${result.query_features||0}；有效三维匹配：${result.correspondences||result.matches?.reduce((n,r)=>n+r.depth_matches,0)||0}；几何内点：${result.inliers||0}。请确认查询照片属于当前房间，并补充覆盖该视角、在不同位置拍摄的参考照片。`;
    $('failureDiagnostic').href=result.urls.pose;
    return;
  }
  result.pose.position_m.forEach((v,i)=>$(['posX','posY','posZ'][i]).textContent=v.toFixed(3));
  $('resultQuality').textContent=`${result.inliers||0} 个可信匹配点 · ${(result.total_seconds??result.seconds??0).toFixed(1)} 秒${result.initial_attempt?' · 增强匹配':''}`;
  if(result.position_error_m!==undefined)$('resultQuality').textContent+=` · 位置误差 ${(result.position_error_m*100).toFixed(1)} cm · 方向误差 ${result.rotation_error_deg.toFixed(2)}°`;
  $('cameraNote').textContent=result.camera?.note||'';$('cameraNote').hidden=!result.camera?.estimated&&!result.sample;
  for(const [id,key] of [['downloadModel','model'],['downloadPose','pose'],['openViewer','viewer']]){$(id).hidden=!result.urls?.[key];if(result.urls?.[key])$(id).href=result.urls[key];else $(id).removeAttribute('href');}
  if(window.innerWidth<760)$('resultCard').scrollIntoView({behavior:'smooth',block:'nearest'});
}
function clearQueryDepth(){
  state.depthFile=null;state.confidenceFile=null;$('depthUnits').value='0.001';
  $('depthInput').value='';$('confidenceInput').value='';$('depthFilename').textContent='';$('confidenceFilename').textContent='';
  $('removeDepth').hidden=true;$('depthModeLabel').textContent='仅照片';
}
function selectQueryDepth(file,confidence=false){
  if(state.busy||!file)return;
  if(!state.file){error('请先选择对应的彩色照片。');return;}
  if(!/\.png$/i.test(file.name)||file.size>(confidence?16:32)*1024**2||!file.size){error('请选择不超过 32 MB 的原始 PNG。');return;}
  if(confidence){if(!state.depthFile){error('请先添加深度 PNG。');return;}state.confidenceFile=file;$('confidenceFilename').textContent=file.name;}
  else{state.depthFile=file;state.confidenceFile=null;$('confidenceFilename').textContent='';$('depthFilename').textContent=file.name;$('removeDepth').hidden=false;$('depthModeLabel').textContent='照片 + 深度';}
  state.result=null;$('resultCard').hidden=true;$('focusView').disabled=true;state.viewer?.setPose(null);error('');
}
$('depthDropzone').addEventListener('click',()=>{if(!state.busy)$('depthInput').click();});
$('depthDropzone').addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();if(!state.busy)$('depthInput').click();}});
for(const type of ['dragover','drop'])$('depthDropzone').addEventListener(type,event=>{event.preventDefault();if(type==='drop')selectQueryDepth(event.dataTransfer?.files[0]);});
$('depthInput').addEventListener('change',event=>selectQueryDepth(event.target.files[0]));
$('confidenceInput').addEventListener('change',event=>selectQueryDepth(event.target.files[0],true));
$('chooseConfidence').addEventListener('click',()=>$('confidenceInput').click());
$('removeDepth').addEventListener('click',()=>{clearQueryDepth();state.result=null;$('resultCard').hidden=true;$('focusView').disabled=true;state.viewer?.setPose(null);});
$('localizeButton').addEventListener('click',()=>begin(false));
$('sampleButton').addEventListener('click',openSamples);
$('importCalibration').addEventListener('click',()=>$('calibrationInput').click());
$('calibrationInput').addEventListener('change',async event=>{
  const file=event.target.files[0];if(!file)return;
  try{
    const value=JSON.parse(await file.text());
    const saved=await api('/api/calibration',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
    $('savedOption').disabled=false;$('cameraMode').value='saved';
    $('calibrationStatus').textContent=`参数已保存：${saved.width} × ${saved.height} 像素`;
    $('cameraMode').dispatchEvent(new Event('change'));error('');
  }catch(e){error(`参数导入失败：${e.message}`);}
});
$('cameraMode').addEventListener('change',()=>{
  const saved=$('cameraMode').value==='saved';
  const dataset=$('cameraMode').value==='dataset';
  $('cameraModeLabel').textContent=dataset?'7-Scenes 参数':saved?'已保存参数':'自动估算';
  if(dataset){$('cameraHelp').textContent='适用于原始 640×480 的 7-Scenes 照片。使用近似 RGB 内参，测试照片不加入参考库。';return;}
  $('cameraHelp').textContent=saved?'仅对相同镜头、相同裁剪和方向复用。更换镜头或拍摄模式后，请导入对应参数。':
    '优先使用照片中的焦距信息。自动模式的参数为估算值，可导入标定参数提高可靠性。';
});
$('showReferences').addEventListener('change',()=>state.viewer?.setReferences($('showReferences').checked));
$('opacity').addEventListener('input',()=>state.viewer?.setOpacity(Number($('opacity').value)));
$('resetView').addEventListener('click',()=>state.viewer?.reset());
$('focusView').addEventListener('click',()=>state.viewer?.focus());
loadRooms().then(()=>{status();try{const pending=localStorage.getItem('room-build');if(pending){state.pendingRoom=pending;watchBuild(pending);}}catch(e){}});
function roomProgress(message,fraction){
  $('roomUploadProgress').hidden=false;$('roomUploadText').textContent=message;
  $('roomUploadBar').style.width=`${Math.max(2,Math.min(100,fraction*100))}%`;
}
function roomError(message){$('roomUploadError').textContent=message;$('roomUploadError').hidden=!message;}
function uploadControls(){
  const disabled=state.uploading||Boolean(state.pendingRoom);
for(const id of ['prepareRoomButton','roomModelInput','roomRefsInput','newRoomName','roomFormat','maxTestFrames','maxReferences','sevenCoordinates','worldTransform'])$(id).disabled=disabled;
  for(const id of ['roomModelDropzone','roomRefsDropzone'])$(id).setAttribute('aria-disabled',String(disabled));
  $('closeRoomDialog').disabled=state.uploading;
  controls();
}
$('addRoom').addEventListener('click',()=>{
  if(!state.pendingRoom){roomError('');$('roomUploadProgress').hidden=true;}
  $('roomDialog').showModal();uploadControls();
});
$('closeRoomDialog').addEventListener('click',()=>$('roomDialog').close());
$('roomDialog').addEventListener('cancel',event=>{if(state.uploading)event.preventDefault();});
function go2Format(){return $('roomFormat').value==='go2';}
function updateImportFormat(){
  const go2=go2Format(), tile=$('roomRefsDropzone');
  $('roomModelDropzone').querySelector('strong').textContent=go2?'GLB（可选，须与 Go2 坐标对齐）':'3D model';
  $('go2Help').hidden=!go2;
  $('clearGo2Model').hidden=!go2||!state.roomFiles.model;
  $('roomForm').querySelector('.import-options').hidden=go2;
  $('roomForm').querySelector('.input-explanation').hidden=go2;
  $('roomForm').querySelector('.room-name-hint').hidden=go2;
  $('roomDialog').querySelector('.dialog-intro').hidden=go2;
  tile.querySelector('strong').textContent=go2?'Go2 · Wi-Fi':'Reference photos and poses';
  tile.querySelector('small').textContent=go2?'ZIP / JSONL · 4 GB':'ZIP · Up to 4 GB';
  tile.querySelectorAll('small')[1].hidden=go2;
  $('roomRefsInput').accept=go2?'.zip,.jsonl':'.zip';
  if(!go2&&/\.jsonl$/i.test(state.roomFiles.references?.name||'')){
    state.roomFiles.references=null;$('roomRefsInput').value='';$('roomRefsName').textContent='未选择文件';
  }
  suggestRoomName();
}
$('roomFormat').addEventListener('change',updateImportFormat);
function suggestRoomName(){
  if(state.roomNameEdited)return;
  if(go2Format()){$('newRoomName').value=(state.roomFiles.references?.name||'').replace(/\.(zip|jsonl)$/i,'').slice(0,80);return;}
  const model=state.roomFiles.model;if(!model){$('newRoomName').value='';return;}
  const base=model.name.replace(/\.glb$/i,'');
  const sequences=[...new Set([...(state.roomFiles.references?.name||'').matchAll(/seq[-_](\d+)/gi)].map(m=>Number(m[1])))].sort((a,b)=>a-b);
  const suffix=sequences.length?'-seq-'+sequences.map(n=>String(n).padStart(2,'0')).join('-'):'';
  $('newRoomName').value=(base.slice(0,Math.max(1,80-suffix.length))+suffix).slice(0,80);
}
function selectRoomFile(file,kind){
  if(!file||state.uploading||state.pendingRoom)return;
  const model=kind==='model',extension=model?/\.glb$/i:go2Format()?/\.(zip|jsonl)$/i:/\.zip$/i;
  if(!extension.test(file.name)){roomError(model?'请选择 GLB 模型。':'请选择参考数据 ZIP。');return;}
  if(!file.size||file.size>(model?512*1024*1024:4*1024**3)){roomError(model?'模型须大于 0 且不超过 512 MB。':'参考 ZIP 须大于 0 且不超过 4 GB。');return;}
  state.roomFiles[kind]=file;
  if(kind==='model')$('clearGo2Model').hidden=!go2Format();
  $(model?'roomModelName':'roomRefsName').textContent=file.name;
  suggestRoomName();roomError('');
}
$('clearGo2Model').addEventListener('click',()=>{if(state.uploading||state.pendingRoom)return;state.roomFiles.model=null;$('roomModelInput').value='';$('roomModelName').textContent='未选择文件';$('clearGo2Model').hidden=true;});
function clearRoomFiles(){
  $('clearGo2Model').hidden=true;
  state.roomFiles={model:null,references:null};state.roomNameEdited=false;
  for(const id of ['roomModelInput','roomRefsInput','newRoomName'])$(id).value='';
  for(const id of ['roomModelName','roomRefsName'])$(id).textContent='未选择文件';
}
$('newRoomName').addEventListener('input',()=>{state.roomNameEdited=Boolean($('newRoomName').value.trim());});
for(const [input,target,kind] of [['roomModelInput','roomModelDropzone','model'],['roomRefsInput','roomRefsDropzone','references']]){
  $(input).addEventListener('change',()=>selectRoomFile($(input).files[0],kind));
  $(target).addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();if(!state.uploading&&!state.pendingRoom)$(input).click();}});
  for(const type of ['dragenter','dragover'])$(target).addEventListener(type,event=>{event.preventDefault();if(!state.uploading&&!state.pendingRoom)$(target).classList.add('dragging');});
  for(const type of ['dragleave','drop'])$(target).addEventListener(type,event=>{event.preventDefault();$(target).classList.remove('dragging');});
  $(target).addEventListener('drop',event=>{if(event.dataTransfer?.files?.length!==1){roomError('每个框请只放入一个文件。');return;}selectRoomFile(event.dataTransfer.files[0],kind);});
}
window.addEventListener('room-language-change',()=>{loadRooms();if(!state.currentRoom||state.currentRoom==='empty')$('roomName').textContent=I18n.t(state.currentRoom==='empty'?'尚未选择房间':'你的房间');});
$('sevenCoordinates').addEventListener('change',()=>{$('worldTransform').hidden=$('sevenCoordinates').value!=='custom';});
$('roomSelect').addEventListener('change',async()=>{
  const id=$('roomSelect').value;if(!id)return;
  try{
    state.statusEpoch++;await api('/api/rooms/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id})});
    resetRoom(id);await status();
  }catch(e){error(e.message);await loadRooms();}
});
async function uploadFile(file,kind,label,start,span,onProgress=roomProgress){
  if(!file)throw new Error(`请选择${label}。`);
  const limit=kind==='model'?512*1024*1024:4*1024*1024*1024;
  if(file.size>limit)throw new Error(`${label}超过大小限制。`);
  const key=`room-upload:${kind}:${file.name}:${file.size}:${file.lastModified}`;
  let upload=null;
  try{const saved=localStorage.getItem(key);if(saved)upload=await api(`/api/uploads/${saved}`);}catch(e){}
  if(!upload){
    upload=await api('/api/uploads',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind,filename:file.name,size:file.size})});
    try{localStorage.setItem(key,upload.id);}catch(e){}
  }
  while(upload.offset<file.size){
    const end=Math.min(file.size,upload.offset+upload.chunk_bytes);let sent=false;
    for(let attempt=0;attempt<3&&!sent;attempt++){
      try{
        upload=await api(`/api/uploads/${upload.id}`,{method:'PUT',headers:{'Content-Type':'application/octet-stream','Upload-Offset':String(upload.offset)},body:file.slice(upload.offset,end)});
        sent=true;
      }catch(e){
        if(attempt===2)throw new Error(`${label}上传中断。保留所选文件，再次点击可续传。`);
        upload=await api(`/api/uploads/${upload.id}`);
        if(upload.offset>=end)sent=true;
      }
    }
    onProgress(`${label}：${(upload.offset/1024/1024).toFixed(1)} / ${(file.size/1024/1024).toFixed(1)} MB`,start+span*upload.offset/file.size);
  }
  return upload.id;
}
$('roomForm').addEventListener('submit',async event=>{
  event.preventDefault();if(state.uploading||state.pendingRoom)return;
  if(go2Format()&&!state.roomFiles.references){roomError('请选择 Go2 ZIP 或 samples.jsonl。');return;}
  if(!go2Format()&&(!state.roomFiles.model||!state.roomFiles.references)){roomError('请先选择 GLB 模型和参考 ZIP。');return;}
  roomError('');state.uploading=true;uploadControls();
  try{
    let G;
    if($('sevenCoordinates').value==='original')G=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
    if(!go2Format()&&$('sevenCoordinates').value==='custom')G=JSON.parse($('worldTransform').value);
    const options={format:$('roomFormat').value,max_test_frames:Number($('maxTestFrames').value),max_references:Number($('maxReferences').value)};
    if(G)options.world_to_glb=G;
    const model=go2Format()&&!state.roomFiles.model?null:await uploadFile(state.roomFiles.model,'model','三维模型',0,.25);
    const refs=await uploadFile(state.roomFiles.references,go2Format()?'go2':'references','参考数据',go2Format()?0:.25,go2Format() ? .6 : .35);
    roomProgress('上传完成，正在检查文件并准备房间…',.6);
    const room=await api('/api/rooms',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:$('newRoomName').value,auto_name:!state.roomNameEdited,model_upload:model,references_upload:refs,options})});
    state.pendingRoom=room.id;try{localStorage.setItem('room-build',room.id);}catch(e){}
    state.statusEpoch++;resetRoom(room.id);await loadRooms();status();watchBuild(room.id);
  }catch(e){roomError(e.message);}
  finally{state.uploading=false;uploadControls();}
});
async function watchBuild(id){
  try{
    const room=await api(`/api/rooms/${id}`);
    if(room.reuse_id){
      if(state.currentRoom===id){state.statusEpoch++;await api('/api/rooms/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:room.reuse_id})});resetRoom(room.reuse_id);}
    }else if(room.phase==='error'){throw new Error(room.message);}
    else if(!room.ready){roomProgress(room.message||'正在准备房间…',.6+.38*(room.progress||0));setTimeout(()=>watchBuild(id),1000);return;}
    state.pendingRoom=null;try{localStorage.removeItem('room-build');}catch(e){}
    roomProgress(room.reuse_id?'已复用已有参考库，可以开始定位':'房间已准备好，可以开始定位',1);
    $('roomDialog').close();clearRoomFiles();uploadControls();await loadRooms();status();
  }catch(e){
    state.pendingRoom=null;try{localStorage.removeItem('room-build');}catch(e){}
    roomError(e.message);uploadControls();
  }
}

$('renameRoom').addEventListener('click',()=>{
  const room=state.rooms.find(r=>r.id===state.currentRoom);if(!room)return;
  state.managedRoom=room.id;$('renameInput').value=room.name;$('renameError').hidden=true;$('renameDialog').showModal();$('renameInput').focus();
});
$('cancelRename').addEventListener('click',()=>$('renameDialog').close());
$('renameForm').addEventListener('submit',async event=>{
  event.preventDefault();if(state.managementBusy)return;state.managementBusy=true;controls();
  try{await api(`/api/rooms/${state.managedRoom}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:$('renameInput').value})});$('renameDialog').close();await loadRooms();await status();}
  catch(e){$('renameError').textContent=e.message;$('renameError').hidden=false;}
  finally{state.managementBusy=false;controls();}
});
$('deleteRoom').addEventListener('click',()=>{
  const room=state.rooms.find(r=>r.id===state.currentRoom);if(!room)return;
  state.managedRoom=room.id;$('deleteError').hidden=true;
  $('deleteDescription').textContent=room.builtin?`从列表移除“${room.name}”。示例源文件保留。`:`删除“${room.name}”的参考库和定位结果。你原来的 GLB、ZIP 和照片文件保留。`;
  $('deleteDialog').showModal();
});
$('cancelDelete').addEventListener('click',()=>$('deleteDialog').close());
async function confirmRoomDeletion(event){
  event.preventDefault();
  if(state.managementBusy)return;
  const button=$('confirmDelete'), label=button.textContent;
  state.managementBusy=true;
  try{
    button.disabled=true;
    button.textContent=document.documentElement.lang.startsWith('zh')?'正在删除…':'Deleting…';
    $('cancelDelete').disabled=true;
    $('deleteError').hidden=true;
    state.statusEpoch++;
    const value=await api('/api/rooms/'+encodeURIComponent(state.managedRoom),{method:'DELETE'});
    $('deleteDialog').close();
    resetRoom(value.active||'empty');
    await loadRooms();await status();
  }catch(e){
    if($('deleteDialog').open){$('deleteError').textContent=e.message;$('deleteError').hidden=false;}
    else error(e.message);
  }finally{
    state.managementBusy=false;button.disabled=false;button.textContent=label;
    $('cancelDelete').disabled=false;controls();
  }
}
$('confirmDelete').addEventListener('click',confirmRoomDeletion);
$('deleteForm').addEventListener('submit',confirmRoomDeletion);

function evaluationProgress(message,fraction){
  $('evaluationProgress').hidden=false;$('evaluationProgressText').textContent=message;
  $('evaluationBar').style.width=`${Math.max(2,Math.min(100,fraction*100))}%`;
}
function evaluationError(message){$('evaluationError').textContent=message;$('evaluationError').hidden=!message;}
function setThresholdStatus(message=''){
  const status=$('thresholdStatus');
  status.textContent=message;
  status.hidden=!message;
}
function selectTestFile(file){
  if(state.busy||state.uploading||!file)return;
  if(!/\.zip$/i.test(file.name)){evaluationError('请选择测试序列 ZIP。');return;}
  if(!file.size||file.size>4*1024**3){evaluationError('测试 ZIP 须大于 0 且不超过 4 GB。');return;}
  state.testFile=file;
  $('testSequenceName').textContent=`${file.name} · ${(file.size/1024/1024).toFixed(1)} MB`;
  evaluationError('');controls();
}
$('testSequenceInput').addEventListener('change',()=>selectTestFile($('testSequenceInput').files[0]));
$('testDropzone').addEventListener('click',()=>{if(!state.busy&&!state.uploading)$('testSequenceInput').click();});
$('testDropzone').addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();if(!state.busy&&!state.uploading)$('testSequenceInput').click();}});
for(const name of ['dragenter','dragover'])$('testDropzone').addEventListener(name,event=>{event.preventDefault();if(!state.busy&&!state.uploading)$('testDropzone').classList.add('dragging');});
for(const name of ['dragleave','drop'])$('testDropzone').addEventListener(name,event=>{event.preventDefault();$('testDropzone').classList.remove('dragging');});
$('testDropzone').addEventListener('drop',event=>selectTestFile(event.dataTransfer?.files[0]));
$('evaluationForm').addEventListener('submit',async event=>{
  event.preventDefault();if(state.busy||!state.ready||!state.batchSupported||!state.testFile)return;
  clearTimeout(state.recalcTimer);state.recalcGeneration++;state.evaluationId=null;state.evaluationResult=null;
  state.busy=true;state.uploading=true;controls();evaluationError('');setThresholdStatus();$('evaluationResults').hidden=true;
  const room=state.currentRoom;
  try{
    evaluationProgress('正在上传测试 ZIP…',.01);
    const upload=await uploadFile(state.testFile,'tests','测试 ZIP',0,.15,evaluationProgress);
    const job=await api('/api/evaluate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      room_id:room,test_upload:upload,count:Number($('evaluationCount').value),use_depth:$('evaluationUseDepth').checked,
      position_threshold_m:Number($('positionThreshold').value)/100,rotation_threshold_deg:Number($('rotationThreshold').value)})});
    state.uploading=false;state.evaluationJob=job.id;
    $('cancelEvaluation').hidden=false;$('cancelEvaluation').disabled=false;
    await watchEvaluation(job.id,room);
  }catch(e){evaluationError(e.message);}
  finally{state.busy=false;state.uploading=false;state.evaluationJob=null;$('cancelEvaluation').hidden=true;controls();}
});
$('cancelEvaluation').addEventListener('click',async()=>{
  if(!state.evaluationJob)return;$('cancelEvaluation').disabled=true;
  try{await api(`/api/jobs/${state.evaluationJob}/cancel`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});evaluationProgress('将在当前照片处理完成后停止，保留已有结果。',.95);}
  catch(e){evaluationError(e.message);$('cancelEvaluation').disabled=false;}
});
async function watchEvaluation(id,room){
  while(true){
    const job=await api(`/api/jobs/${id}`);
    if(job.status==='error')throw new Error(job.message);
    evaluationProgress(job.message||'正在测试…',.15+.85*(job.progress||0));
    if(job.status==='done'){
      $('evaluationProgress').hidden=true;
      if(room===state.currentRoom){
        state.evaluationId=id;
        showEvaluation(job.result);
        const summary=job.result.summary;
        setThresholdStatus(summary.unscored_count&&summary.scoring_available===false?'未提供统一坐标的真值，修改门槛不会产生准确率。':'');
      }
      return;
    }
    await new Promise(resolve=>setTimeout(resolve,750));
  }
}
function showEvaluation(result){
  state.evaluationResult=result;
  const s=result.summary;
  const percent=value=>value===null?'无独立测试图片':`${(value*100).toFixed(1)}%`;
  $('evaluationResults').hidden=false;
  $('evaluationSummary').textContent=`${s.cancelled?'已停止 · ':''}ZIP 共 ${s.available_count} 张，均匀选取 ${s.selected_count} 张，已处理 ${s.completed_count} 张；独立测试 ${s.tested_count} 张，训练原图重复 ${s.overlap_count} 张，输入错误 ${s.input_error_count} 张。`;
  $('evaluationSuccess').textContent=percent(s.localization_rate);
  $('evaluationAccuracy').textContent=s.unscored_count&&s.scoring_available===false?I18n.t('未评分'):percent(s.accuracy_rate);
  $('evaluationPosition').textContent=s.position_error_m?`${(s.position_error_m.median*100).toFixed(1)} cm`:'—';
  $('evaluationRotation').textContent=s.rotation_error_deg?`${s.rotation_error_deg.median.toFixed(2)}°`:'—';
  let detail=`门槛：位置 ≤ ${(s.position_threshold_m*100).toFixed(2)} cm 且方向 ≤ ${s.rotation_threshold_deg}°。通过 ${s.accurate_count}/${s.tested_count} 张，返回位置 ${s.localized_count}/${s.tested_count} 张。`;
  if(s.unscored_count&&s.scoring_available===false)detail=I18n.t('独立扫描尚未与训练房间对齐，仅输出定位结果，不计算准确率和位置误差。');
  if(s.position_error_m)detail+=` 位置平均 ${(s.position_error_m.mean*100).toFixed(1)} cm，P90 ${(s.position_error_m.p90*100).toFixed(1)} cm；方向平均 ${s.rotation_error_deg.mean.toFixed(2)}°，P90 ${s.rotation_error_deg.p90.toFixed(2)}°。`;
  if(s.mean_localization_seconds!==null)detail+=` 平均每张 ${s.mean_localization_seconds.toFixed(2)} 秒。`;
  if(s.use_depth)detail+=' 提供深度 '+(s.depth_provided_count||0)+' 张，可用 '+(s.depth_used_count||0)+' 张，优化位置 '+(s.depth_refined_count||0)+' 张。';
  $('evaluationDetail').textContent=detail;
  $('evaluationCoordinateNote').hidden=!result.results.some(r=>r.score_pose&&r.scoring_note==='matching_alignment_assumed_shared_frame');
  $('evaluationCoordinateNote').textContent='按导出位姿评分，假定测试与训练共享坐标。对齐矩阵一致不能独立证明两次扫描已配准。';
  $('evaluationJson').href=result.urls.json;$('evaluationCsv').href=result.urls.csv;
  const reasons={reference_image_overlap:'与训练原图重复，已排除',pnp_ransac_failed:'几何检验未通过',too_few_2d_3d_correspondences:'有效三维匹配不足',no_valid_depth_matches:'没有可用三维匹配'};
  $('evaluationRows').replaceChildren(...result.results.map(r=>{
    const tr=document.createElement('tr');
    const values=[r.query_id,r.reference_overlap?'排除':r.input_error?'输入错误':r.accurate?'准确':r.success?(r.score_pose===false?'已定位，未评分':'超出门槛'):'定位失败',
      r.position_error_m===undefined?'—':`${(r.position_error_m*100).toFixed(1)} cm`,
      r.rotation_error_deg===undefined?'—':`${r.rotation_error_deg.toFixed(2)}°`,`${r.seconds.toFixed(2)} s`,reasons[r.reason]||r.reason||''];
    values.forEach((value,column)=>{
      const td=document.createElement('td');
      if(column===0){
        const button=document.createElement('button');button.type='button';button.className='batch-photo-button';
        if(r.urls?.thumbnail){const img=document.createElement('img');img.src=r.urls.thumbnail;img.loading='lazy';img.alt='';button.append(img);}
        const label=document.createElement('span');label.textContent=value;button.append(label);
        button.addEventListener('click',()=>openBatchPhoto(result.results.indexOf(r)));td.append(button);
      }else td.textContent=value;
      tr.append(td);
    });
    return tr;
  }));
}


function recalculateThresholds(){
  clearTimeout(state.recalcTimer);
  if(!state.evaluationId||!state.evaluationResult||state.busy)return;
  if(state.evaluationResult.summary.unscored_count&&state.evaluationResult.summary.scoring_available===false){setThresholdStatus('未提供统一坐标的真值，修改门槛不会产生准确率。');return;}
  const generation=++state.recalcGeneration,id=state.evaluationId,room=state.currentRoom;
  const position=Number($('positionThreshold').value)/100,rotation=Number($('rotationThreshold').value);
  if(!Number.isFinite(position)||!Number.isFinite(rotation)||position<=0||position>100||rotation<=0||rotation>180){
    setThresholdStatus('请输入有效的正数误差门槛。');return;
  }
  setThresholdStatus('正在根据当前位姿误差重新统计…');
  for(const link of ['evaluationJson','evaluationCsv'])$(link).removeAttribute('href');
  state.recalcTimer=setTimeout(()=>{
    state.recalcChain=state.recalcChain.catch(()=>{}).then(async()=>{
      if(generation!==state.recalcGeneration||id!==state.evaluationId)return;
      try{
        const result=await api(`/api/jobs/${id}/thresholds`,{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({position_threshold_m:position,rotation_threshold_deg:rotation})});
        if(generation!==state.recalcGeneration||room!==state.currentRoom||id!==state.evaluationId)return;
        showEvaluation(result);evaluationError('');
        setThresholdStatus('已重新统计并更新下载报告；照片未重新定位。');
      }catch(e){if(generation===state.recalcGeneration){evaluationError(e.message);setThresholdStatus('统计未更新，请检查门槛后重试。');}}
    });
  },250);
}
for(const id of ['positionThreshold','rotationThreshold']){
  $(id).addEventListener('input',recalculateThresholds);$(id).addEventListener('change',recalculateThresholds);
}

// Display transforms only. Neither upload bytes, calibration nor solver inputs
// contain this angle; changing a preview never runs localization again.
function resetPreviewRotation(){state.previewRotation=0;$('previewTools').hidden=true;rotatePreview(0);}
function rotatePreview(delta){
  state.previewRotation=(state.previewRotation+delta+4)%4;
  const image=$('photoPreview'),box=$('dropzone');
  const w=image.naturalWidth||box.clientWidth||300,h=image.naturalHeight||box.clientHeight||210;
  const odd=state.previewRotation%2;
  const scale=Math.min((box.clientWidth||300)/(odd?h:w),(box.clientHeight||210)/(odd?w:h));
  image.style.width=`${w*scale}px`;image.style.height=`${h*scale}px`;
  image.style.transform=`translate(-50%,-50%) rotate(${state.previewRotation*90}deg)`;
  $('previewAngle').textContent=`${state.previewRotation*90}°`;
}
$('photoPreview').addEventListener('load',()=>rotatePreview(0));
window.addEventListener('resize',()=>rotatePreview(0));
$('rotatePhotoLeft').addEventListener('click',()=>rotatePreview(-1));
$('rotatePhotoRight').addEventListener('click',()=>rotatePreview(1));
$('resetPhotoRotation').addEventListener('click',()=>{state.previewRotation=0;rotatePreview(0);});

async function openSamples(){
  if(state.busy||!state.ready)return;
  const room=state.currentRoom;$('sampleDialog').showModal();$('sampleGrid').replaceChildren();$('sampleError').hidden=true;
  $('sampleNote').textContent='正在读取示例照片…';$('sampleSearch').value='';state.sampleLimit=48;
  try{
    const value=await api('/api/samples');if(room!==state.currentRoom)return;
    state.samples=value.items;
    $('sampleNote').textContent=value.held_out?'来自独立测试集，点击照片开始定位。':'来自训练参考照片，仅用于演示；定位时会排除所选原图。';
    renderSamples();
  }catch(e){$('sampleError').textContent=e.message;$('sampleError').hidden=false;}
}
function renderSamples(){
  const term=$('sampleSearch').value.trim().toLowerCase(),rows=state.samples.filter(r=>r.id.toLowerCase().includes(term));
  $('sampleGrid').replaceChildren(...rows.slice(0,state.sampleLimit).map(row=>{
    const button=document.createElement('button');button.type='button';button.className='sample-tile';
    const image=document.createElement('img');image.src=row.thumbnail_url;image.alt='';image.loading='lazy';
    const label=document.createElement('span');label.textContent=row.id;button.append(image,label);
    button.addEventListener('click',()=>{$('sampleDialog').close();showPhoto(row.preview_url);begin(true,row.id);});return button;
  }));
  $('moreSamples').hidden=rows.length<=state.sampleLimit;
}
$('closeSamples').addEventListener('click',()=>$('sampleDialog').close());
$('sampleSearch').addEventListener('input',()=>{state.sampleLimit=48;renderSamples();});
$('moreSamples').addEventListener('click',()=>{state.sampleLimit+=48;renderSamples();});

function openBatchPhoto(index){
  const rows=state.evaluationResult?.results||[],row=rows[index];if(!row)return;
  state.batchPhotoIndex=index;$('batchPhotoTitle').textContent=row.query_id;
  $('batchPhotoPreview').hidden=!row.urls?.preview;$('batchPhotoPreview').src=row.urls?.preview||'';
  $('batchPhotoStatus').textContent=row.reference_overlap?'与训练原图重复，已排除':row.input_error?'输入错误':row.success?(row.score_pose===false?'已定位，未评分':row.accurate?'准确':'超出门槛'):'定位失败';
  const details=[['位置 · 米',row.pose?.position_m?.map(x=>x.toFixed(3)).join(' / ')||'—'],
    ['方向四元数 · xyzw',row.pose?.quaternion_xyzw?.map(x=>x.toFixed(4)).join(' / ')||'—'],
    ['位置误差',row.position_error_m===undefined?'—':`${(row.position_error_m*100).toFixed(1)} cm`],
    ['方向误差',row.rotation_error_deg===undefined?'—':`${row.rotation_error_deg.toFixed(2)}°`],
    ['几何内点',String(row.inliers||0)],['耗时',`${row.seconds.toFixed(2)} s`],['原因',row.reason||'—'],
    ['查询深度',row.query_depth?.used?'已使用':row.query_depth?.reason||'—']];
  $('batchPhotoDetails').replaceChildren(...details.flatMap(([key,value])=>{const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=key;dd.textContent=value;return [dt,dd];}));
  $('batchInlierOption').hidden=!row.urls?.inliers;$('batchShowInliers').checked=false;
  $('previousBatchPhoto').disabled=index===0;$('nextBatchPhoto').disabled=index===rows.length-1;
  $('showBatchPose').disabled=!row.success||!row.pose;
  if(!$('batchPhotoDialog').open)$('batchPhotoDialog').showModal();
}
$('closeBatchPhoto').addEventListener('click',()=>$('batchPhotoDialog').close());
$('previousBatchPhoto').addEventListener('click',()=>openBatchPhoto(state.batchPhotoIndex-1));
$('nextBatchPhoto').addEventListener('click',()=>openBatchPhoto(state.batchPhotoIndex+1));
$('batchShowInliers').addEventListener('change',()=>{const row=state.evaluationResult.results[state.batchPhotoIndex];$('batchPhotoPreview').src=$('batchShowInliers').checked?row.urls.inliers:row.urls.preview;});
$('showBatchPose').addEventListener('click',async()=>{
  const row=state.evaluationResult.results[state.batchPhotoIndex];if(!row.success||!row.pose)return;
  state.file=null;clearQueryDepth();resetPreviewRotation();
  if(row.urls?.preview)showPhoto(row.urls.preview);
  $('filename').textContent=row.query_id;$('fileSize').textContent=I18n.t('批量结果');$('photoInput').value='';
  state.result=row;showResult(row);controls();await drawScene();state.viewer?.focus();$('focusView').disabled=false;
  $('batchPhotoDialog').close();document.querySelector('.viewer-card').scrollIntoView({behavior:'smooth',block:'center'});
});

function resetSurvey(){
  state.surveyGeneration=(state.surveyGeneration||0)+1;
  state.surveyRows=[];
  state.surveyName='';
  $('surveyRows').replaceChildren();
  $('surveyStatus').textContent='';
  $('surveyExport').disabled=true;
  state.viewer?.setSurvey?.([],false);
}
function readSurveyLine(line,lineNumber){
  let record;
  try{record=JSON.parse(line);}catch{}
  const valid=record && typeof record.photo==='string' && record.photo.length>0;
  return {
    line:lineNumber, index:record?.index??null, photo:valid?record.photo:null,
    scheduled_unix_s:record?.scheduled_unix_s??null,
    wifi:record?.telemetry?.wifi??null, wifi_age_s:record?.age_s?.wifi??null,
    issues:record?.issues??{}, pose:null, status:valid?'pending':'invalid_record'
  };
}
function surveyPhotoIndex(files,manifest){
  const parent=manifest.webkitRelativePath.slice(0,-manifest.name.length);
  const paths=new Map(), names=new Map();
  for(const file of files){
    if(!file.webkitRelativePath.startsWith(parent)||!file.name.match(/\.jpe?g$/i))continue;
    paths.set(file.webkitRelativePath.slice(parent.length),file);
    names.set(file.name,names.has(file.name)?null:file);
  }
  return photo=>paths.get(photo)||(!photo.includes('/')?names.get(photo):null);
}
async function localizeSurveyPhoto(file){
  const form=new FormData();
  form.append('image',file,file.name);
  form.append('mode','auto');
  const job=await api('/api/localize',{method:'POST',body:form});
  for(;;){
    const current=await api('/api/jobs/'+job.id);
    if(current.status==='done')return current.result;
    if(current.status==='error')throw new Error(current.message);
    await new Promise(resolve=>setTimeout(resolve,250));
  }
}
function addSurveyRow(row){
  const labels={localized:'已定位',missing_photo:'缺少照片',no_pose:'无可靠位姿',invalid_record:'采样记录格式错误'};
  const tr=document.createElement('tr');
  for(const value of [row.photo??'#'+row.line,row.wifi?.ssid,row.wifi?.rssi_dbm,
    row.pose?.position_m.map(n=>n.toFixed(2)).join(', '),I18n.t(labels[row.status]||row.reason||row.status)]){
    const cell=document.createElement('td');
    cell.textContent=value??'·';
    tr.append(cell);
  }
  $('surveyRows').append(tr);
}
$('surveyFolder').addEventListener('change',()=>{resetSurvey();controls();});
$('surveyVisible').addEventListener('change',()=>state.viewer?.setSurvey?.(state.surveyRows||[],$('surveyVisible').checked));
$('surveyStop').addEventListener('click',()=>{state.surveyStop=true;$('surveyStop').disabled=true;});
$('surveyStart').addEventListener('click',async()=>{
  if(state.busy||!state.ready)return;
  resetSurvey();
  const files=Array.from($('surveyFolder').files);
  const manifests=files.filter(file=>file.name==='samples.jsonl'&&!file.webkitRelativePath.includes('/__MACOSX/'));
  if(manifests.length!==1){error(I18n.t('请选择仅包含一个 samples.jsonl 的录制目录。'));return;}
  const manifest=manifests[0], findPhoto=surveyPhotoIndex(files,manifest);
  const generation=state.surveyGeneration;
  state.surveyName=manifest.webkitRelativePath.split('/').slice(-2,-1)[0];
  state.surveyStop=false;state.busy=true;controls();error('');
  $('surveyStop').disabled=false;$('surveyStop').hidden=false;
  try{
    const rows=(await manifest.text()).split(/\r?\n/).map((line,i)=>line.trim()?readSurveyLine(line,i+1):null).filter(Boolean);
    if(generation!==state.surveyGeneration)return;
    state.surveyTotal=rows.length;
    $('surveyStatus').textContent='0 / '+rows.length;
    for(const row of rows){
      if(state.surveyStop||generation!==state.surveyGeneration)break;
      if(row.status==='pending'){
        const file=findPhoto(row.photo);
        if(!file)row.status='missing_photo';
        else try{
          const result=await localizeSurveyPhoto(file);
          row.status=result.success?'localized':'no_pose';
          row.pose=result.success?result.pose:null;
          row.reason=result.reason??null;
        }catch(e){row.status='error';row.reason=e.message;}
      }
      if(generation!==state.surveyGeneration)break;
      state.surveyRows.push(row);
      addSurveyRow(row);
      $('surveyStatus').textContent=state.surveyRows.length+' / '+rows.length;
      if(row.pose)state.viewer?.setSurvey?.(state.surveyRows,$('surveyVisible').checked);
    }
  }catch(e){error(e.message);}
  finally{
    state.busy=false;controls();$('surveyStop').hidden=true;
    $('surveyExport').disabled=!state.surveyRows.length;
  }
});
$('surveyExport').addEventListener('click',()=>{
  const data={recording:state.surveyName,room_id:state.currentRoom,room_name:$('roomName').textContent,
    pose_frame:'RoomLocate room',samples_total:state.surveyTotal,samples_processed:state.surveyRows.length,samples:state.surveyRows};
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download=state.surveyName+'_wifi.json';
  link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});

function showGo2Legend(scene){
  const samples=scene.go2_samples;
  $('go2Legend').hidden=!samples;
  if(!samples)return;
  $('go2Download').href=scene.model_url;
  const levels=samples.map(row=>row.rssi_dbm);
  const [low,high]=levels.reduce(([a,b],v)=>[Math.min(a,v),Math.max(b,v)],[Infinity,-Infinity]);
  $('go2Range').textContent=!levels.length?'0 Wi-Fi':low===high?low+' dBm':('🔴 '+low+' dBm · 🟢 '+high+' dBm');
  const picker=$('go2Sample');
  picker.replaceChildren(new Option('Wi-Fi · '+samples.length,''));
  samples.forEach((row,i)=>picker.add(new Option((row.photo||i+1)+' · '+(row.ssid||'Wi-Fi')+' · '+row.rssi_dbm+' dBm',i)));
}
$('go2Visible').addEventListener('change',()=>state.viewer?.toggleRoomWifi($('go2Visible').checked));
$('go2Sample').addEventListener('change',()=>{
  const value=$('go2Sample').value;
  if(value!=='')state.viewer?.focusPoint(state.scene.go2_samples[Number(value)].position_m);
});
