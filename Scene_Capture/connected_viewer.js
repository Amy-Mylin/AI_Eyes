import * as THREE from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/build/three.module.js';
import {OrbitControls} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/examples/jsm/controls/OrbitControls.js';
import {GLTFLoader} from 'E:/AI_Eyes/Scene_Capture/gpu_view/node_modules/three/examples/jsm/loaders/GLTFLoader.js';
const canvas=document.querySelector('canvas'),status=document.querySelector('#status');
const renderer=new THREE.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.setClearColor('#142229');
const camera=new THREE.PerspectiveCamera(58,1,.02,100),scene=new THREE.Scene(),controls=new OrbitControls(camera,canvas);
controls.enableDamping=true;controls.minDistance=.05;controls.maxDistance=60;
scene.add(new THREE.AmbientLight(0xffffff,.9));const light=new THREE.DirectionalLight(0xffffff,1.1);light.position.set(3,-4,8);scene.add(light);
let objects=[],model=null,center=new THREE.Vector3(),extent=1,startUp=new THREE.Vector3(0,0,1),startMatrix=null;
async function floats(url){return new Float32Array(await (await fetch(url)).arrayBuffer());}
function clear(){const geometries=new Set(),materials=new Set(),textures=new Set();for(const object of objects){scene.remove(object);object.traverse(child=>{if(child.geometry)geometries.add(child.geometry);for(const material of (Array.isArray(child.material)?child.material:child.material?[child.material]:[])){materials.add(material);for(const value of Object.values(material))if(value?.isTexture)textures.add(value);}});}for(const resource of [...textures,...materials,...geometries])resource.dispose();objects=[];}
function full(){camera.fov=58;camera.up.copy(startUp);const direction=new THREE.Vector3(0,-.3,-1).transformDirection(startMatrix);camera.position.copy(center).addScaledVector(direction,extent*.68);camera.lookAt(center);controls.target.copy(center);controls.update();}
function front(){camera.up.copy(startUp);camera.position.setFromMatrixPosition(startMatrix);const direction=new THREE.Vector3(0,0,1).transformDirection(startMatrix);controls.target.copy(camera.position).addScaledVector(direction,Math.max(.8,camera.position.distanceTo(center)));camera.lookAt(controls.target);controls.update();}
document.querySelector('#full').onclick=full;document.querySelector('#front').onclick=front;
document.querySelector('#top').onclick=()=>{const forward=new THREE.Vector3(0,0,1).transformDirection(startMatrix);forward.addScaledVector(startUp,-forward.dot(startUp));if(forward.length()<.01)forward.set(1,0,0);camera.up.copy(forward.normalize());camera.position.copy(center).addScaledVector(startUp,extent*1.1);camera.lookAt(center);controls.target.copy(center);controls.update();};
document.querySelector('#mode').onchange=()=>{for(const object of objects)object.visible=object.userData.mode===document.querySelector('#mode').value;};
async function load(id){
 clear();status.textContent='读取已保存的统一坐标模型…';const base=id+'/';model=await (await fetch(base+'model.json')).json();
 const [positions,colors,voxels,voxelColors]=await Promise.all(['positions.bin','colors.bin','voxels.bin','voxel-colors.bin'].map(name=>floats(base+name)));
 const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(positions,3));geometry.setAttribute('color',new THREE.BufferAttribute(colors,3));
 const pointObject=new THREE.Points(geometry,new THREE.PointsMaterial({vertexColors:true,size:.035,sizeAttenuation:true}));pointObject.userData.mode='points';scene.add(pointObject);objects.push(pointObject);
 if(model.mesh_triangles){
  const [position,colorBytes,indexBytes]=await Promise.all(['mesh-positions.bin','mesh-colors.bin','mesh-indices.bin'].map(name=>fetch(base+name).then(r=>r.arrayBuffer())));
  const meshGeometry=new THREE.BufferGeometry();meshGeometry.setAttribute('position',new THREE.BufferAttribute(new Float32Array(position),3));meshGeometry.setAttribute('color',new THREE.BufferAttribute(new Float32Array(colorBytes),3));meshGeometry.setIndex(new THREE.BufferAttribute(new Uint32Array(indexBytes),1));meshGeometry.computeVertexNormals();
  const surface=new THREE.Mesh(meshGeometry,new THREE.MeshStandardMaterial({vertexColors:true,roughness:1,metalness:0,side:THREE.DoubleSide}));surface.userData.mode='mesh';scene.add(surface);objects.push(surface);
 }
 document.querySelector('#mode option[value=mesh]').disabled=!model.mesh_triangles;
 if(model.texture_mesh){
  const gltf=await new GLTFLoader().loadAsync(base+model.texture_mesh);const textured=gltf.scene;textured.applyMatrix4(new THREE.Matrix4().set(1,0,0,0,0,0,-1,0,0,1,0,0,0,0,0,1));
  textured.traverse(child=>{if(child.isMesh){const original=Array.isArray(child.material)?child.material:[child.material];const mapped=original.map(material=>new THREE.MeshBasicMaterial({map:material.map||null,color:0xffffff,vertexColors:!material.map&&child.geometry.hasAttribute('color'),side:THREE.DoubleSide}));child.material=Array.isArray(child.material)?mapped:mapped[0];for(const material of original)material.dispose();}});textured.userData.mode='textured';scene.add(textured);objects.push(textured);
 }
 document.querySelector('#mode option[value=textured]').disabled=!model.texture_mesh;
 if(model.texture_mesh)document.querySelector('#mode').value='textured';else if(model.mesh_triangles)document.querySelector('#mode').value='mesh';else document.querySelector('#mode').value='points';
 const cubes=new THREE.InstancedMesh(new THREE.BoxGeometry(model.voxel_size_m*.96,model.voxel_size_m*.96,model.voxel_size_m*.96),new THREE.MeshStandardMaterial({roughness:1,metalness:0}),model.voxel_count);
 const matrix=new THREE.Matrix4(),color=new THREE.Color();for(let i=0;i<model.voxel_count;i++){matrix.makeTranslation(voxels[i*3],voxels[i*3+1],voxels[i*3+2]);cubes.setMatrixAt(i,matrix);color.setRGB(voxelColors[i*3],voxelColors[i*3+1],voxelColors[i*3+2]);cubes.setColorAt(i,color);}cubes.userData.mode='voxels';scene.add(cubes);objects.push(cubes);
 const box=new THREE.Box3(new THREE.Vector3(...model.bounds[0]),new THREE.Vector3(...model.bounds[1]));box.getCenter(center);extent=box.getSize(new THREE.Vector3()).length();
 startMatrix=new THREE.Matrix4().set(...model.first_camera.flat());startUp=new THREE.Vector3(0,-1,0).transformDirection(startMatrix).normalize();
 status.textContent=`${model.title} · ${model.mapped_frames}/${model.source_frames}个相机机位 · 1个连接图 · ${model.point_count.toLocaleString()}个点。已有录像离线重建，非新相机直播；尺寸尚未独立验收。`;
 const gaussianLink=document.querySelector('#gaussian_link');gaussianLink.hidden=!model.gaussian_link;
 if(model.gaussian_link)gaussianLink.href=model.gaussian_link;
 document.querySelector('#mode').onchange();full();
}
const sources=await (await fetch('models.json')).json();const select=document.querySelector('#source');for(const entry of sources){const option=document.createElement('option');option.value=entry.id;option.textContent=entry.title;select.appendChild(option);}select.onchange=()=>load(select.value).catch(error=>status.textContent=String(error));
select.value=new URLSearchParams(location.search).get('model')||sources[0].id;await load(select.value);
function draw(){const width=canvas.clientWidth,height=canvas.clientHeight;renderer.setSize(width,height,false);camera.aspect=width/height;camera.updateProjectionMatrix();controls.update();renderer.render(scene,camera);requestAnimationFrame(draw);}draw();
