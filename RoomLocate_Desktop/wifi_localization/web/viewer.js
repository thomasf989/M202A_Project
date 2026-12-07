import * as THREE from 'three';
import {GLTFLoader} from './vendor/loaders/GLTFLoader.js';
import {OrbitControls} from './vendor/controls/OrbitControls.js';

export class RoomViewer {
  constructor(element){
    this.element=element;this.scene=new THREE.Scene();this.scene.background=new THREE.Color('#f8faf6');
    this.camera=new THREE.PerspectiveCamera(43,1,.01,1000);
    this.renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
    this.renderer.outputColorSpace=THREE.SRGBColorSpace;this.renderer.toneMapping=THREE.NoToneMapping;
    element.append(this.renderer.domElement);
    this.controls=new OrbitControls(this.camera,this.renderer.domElement);
    this.controls.enableDamping=true;this.controls.screenSpacePanning=true;
    this.model=null;this.poseGroup=new THREE.Group();this.references=new THREE.Group();
    this.scene.add(this.poseGroup,this.references);this.opacity=1;this.epoch=0;
    this.resizeObserver=new ResizeObserver(()=>this.resize());this.resizeObserver.observe(element);
    this.renderer.setAnimationLoop(()=>{this.controls.update();this.renderer.render(this.scene,this.camera);});
  }
  resize(){const w=this.element.clientWidth,h=this.element.clientHeight;if(!w||!h)return;
    this.renderer.setSize(w,h,false);this.camera.aspect=w/h;this.camera.updateProjectionMatrix();}
  disposeObject(object){if(!object)return;object.traverse(node=>{
    node.geometry?.dispose();for(const m of [].concat(node.material||[])){m.map?.dispose();m.dispose();}
  });this.scene.remove(object);}
  clear(){this.roomWifi=null;this.setSurvey([],false);this.poseCenter=null;this.epoch++;this.disposeObject(this.model);this.model=null;
    for(const group of [this.poseGroup,this.references])while(group.children.length){const child=group.children[0];group.remove(child);this.disposeObject(child);}}
  async load(config){this.clear();const epoch=this.epoch;
    const gltf=await new GLTFLoader().loadAsync(config.model_url);if(epoch!==this.epoch){this.disposeObject(gltf.scene);return;}
    this.model=gltf.scene;this.model.traverse(node=>{
      if(config.go2_samples && node.name==='Go2_Heatmap'){
        this.roomWifi=node;node.material=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,transparent:true,opacity:.72,depthWrite:false});return;
      }
      if(config.go2_samples && node.name==='Go2_WiFi'){node.visible=false;return;}
      if(config.go2_samples && node.isPoints){
        node.material.color.set(0x607878);node.material.size=3;node.material.sizeAttenuation=false;
      }
      if(!node.isMesh)return;
      const convert=old=>{if(old.map){old.map.anisotropy=Math.min(8,this.renderer.capabilities.getMaxAnisotropy());}
        return new THREE.MeshBasicMaterial({map:old.map||null,color:old.color||0xb4bcc2,
          vertexColors:Boolean(node.geometry.getAttribute('color')),side:THREE.DoubleSide,
          transparent:this.opacity<1,opacity:this.opacity});};
      node.material=Array.isArray(node.material)?node.material.map(convert):convert(node.material);
    });this.scene.add(this.model);this.bounds=new THREE.Box3().setFromObject(this.model);this.reset();
    const positions=(config.reference_centers||[]).flat();
    if(positions.length){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
      this.references.add(new THREE.Points(geometry,new THREE.PointsMaterial({color:0x6b8d88,size:.025,sizeAttenuation:true})));}
    this.toggleRoomWifi(document.getElementById('go2Visible').checked);
    this.references.visible=Boolean(config.show_references);this.resize();
  }
  reset(){if(!this.bounds)return;const center=this.bounds.getCenter(new THREE.Vector3());
    const size=this.bounds.getSize(new THREE.Vector3());const span=Math.max(size.x,size.y,size.z,.4);
    this.camera.position.copy(center).add(new THREE.Vector3(1.2,.8,1.2).multiplyScalar(span));
    this.camera.near=Math.max(.005,span/2000);this.camera.far=span*100;this.camera.updateProjectionMatrix();
    this.controls.target.copy(center);this.controls.update();}
  setOpacity(value){this.opacity=value;this.model?.traverse(node=>{if(!node.isMesh||node===this.roomWifi)return;for(const m of [].concat(node.material)){m.opacity=value;m.transparent=value<1;m.needsUpdate=true;}});}
  setSurvey(rows,visible){
    if(this.surveyPoints)this.disposeObject(this.surveyPoints);
    this.surveyPoints=null;
    if(!visible)return;
    this.surveyPoints=this.makeWifiPoints(rows,[-80,-50]);
    if(this.surveyPoints)this.scene.add(this.surveyPoints);
  }
  toggleRoomWifi(visible){if(this.roomWifi)this.roomWifi.visible=visible;}
  focusPoint(xyz){
    this.poseCenter=new THREE.Vector3(...xyz);this.focus();
  }
  makeWifiPoints(rows,[low,high]){
    const grid=new Map(),step=.1,radius=1.5;
    for(const row of rows){
      const signal=row.wifi?.rssi_dbm;
      if(!row.pose||!Number.isFinite(signal))continue;
      const [x,y,z]=row.pose.position_m;
      for(let i=Math.ceil((x-radius)/step);i<=Math.floor((x+radius)/step);i++){
        for(let j=Math.ceil((z-radius)/step);j<=Math.floor((z+radius)/step);j++){
          const d=Math.hypot(i*step-x,j*step-z);
          if(d>=radius)continue;
          const key=i+','+j,w=((1-d/radius)/Math.max(.025,d))**2;
          let cell=grid.get(key);
          if(!cell){cell={i,j,w:0,y:0,v:0,id:grid.size};grid.set(key,cell);}
          cell.w+=w;cell.y+=y*w;cell.v+=signal*w;
        }
      }
    }
    if(!grid.size)return;
    const positions=[],colors=[],faces=[];
    for(const {i,j,w,y,v,id} of grid.values()){
      positions.push(i*step,y/w,j*step);
      const t=high===low?.5:THREE.MathUtils.clamp((v/w-low)/(high-low),0,1);
      new THREE.Color().setHSL(t/3,1,.45).toArray(colors,colors.length);
      const b=grid.get((i+1)+','+j),c=grid.get(i+','+(j+1)),d=grid.get((i+1)+','+(j+1));
      if(b&&c&&d)faces.push(id,c.id,b.id,b.id,c.id,d.id);
    }
    const geometry=new THREE.BufferGeometry();
    geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
    geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
    geometry.setIndex(faces);
    return new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({side:THREE.DoubleSide,vertexColors:true,transparent:true,opacity:.72,depthWrite:false}));
  }
  setReferences(value){this.references.visible=value;}
  setPose(pose){while(this.poseGroup.children.length){const child=this.poseGroup.children[0];this.poseGroup.remove(child);this.disposeObject(child);}
    if(!pose)return;const T=pose.T_world_camera_cv;
    const point=p=>new THREE.Vector3(...T.slice(0,3).map(r=>r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]));
    const center=point([0,0,0]),corners=[[-.13,-.10,.35],[.13,-.10,.35],[.13,.10,.35],[-.13,.10,.35]].map(point),lines=[];
    corners.forEach((p,i)=>lines.push(center,p,p,corners[(i+1)%4]));lines.push(center,point([0,0,.48]));
    const geometry=new THREE.BufferGeometry().setFromPoints(lines);
    this.poseGroup.add(new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({color:0xed4943,depthTest:false})));
    const dot=new THREE.Mesh(new THREE.SphereGeometry(.035,16,12),new THREE.MeshBasicMaterial({color:0xed4943,depthTest:false}));dot.position.copy(center);this.poseGroup.add(dot);this.poseCenter=center;
  }
  focus(){if(!this.poseCenter)return;const span=this.bounds.getSize(new THREE.Vector3()).length();
    this.controls.target.copy(this.poseCenter);this.camera.position.copy(this.poseCenter).add(new THREE.Vector3(.7,.45,.7).multiplyScalar(Math.min(span/2,1.2)));this.controls.update();}
}
window.RoomViewer=RoomViewer;
window.dispatchEvent(new Event('room-viewer-ready'));
