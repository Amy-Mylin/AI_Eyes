import * as THREE from '../gpu_view/node_modules/three/build/three.module.js';
import {GLTFLoader} from '../gpu_view/node_modules/three/examples/jsm/loaders/GLTFLoader.js';

// GLB 使用 Y 向上，采集地图使用 Z 向上。照片保留采集时的光照。
export async function photoMesh(bytes){
 const {scene}=await new GLTFLoader().parseAsync(bytes,'');
 scene.applyMatrix4(new THREE.Matrix4().set(1,0,0,0,0,0,-1,0,0,1,0,0,0,0,0,1));
 const replaced=new Map();
 scene.traverse(group=>{
  if(!group.isMesh)return;
  const material=group.material;
  function unlit(source){
   const vertexColors=!source.map&&group.geometry.hasAttribute('color');
   if(!replaced.has(source))replaced.set(source,new Map());
   const variants=replaced.get(source);
   if(!variants.has(vertexColors))variants.set(vertexColors,new THREE.MeshBasicMaterial({
    map:source.map||null,color:source.color||0xffffff,vertexColors,side:THREE.DoubleSide
   }));
   return variants.get(vertexColors);
  }
  group.material=Array.isArray(material)?material.map(unlit):unlit(material);
 });
 for(const source of replaced.keys())source.dispose();
 return scene;
}
