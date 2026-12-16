import * as T from '../gpu_view/node_modules/three/build/three.module.js';
import { OrbitControls } from '../gpu_view/node_modules/three/examples/jsm/controls/OrbitControls.js';
import './campus_splat.js';

// 校园、分层图和高斯渲染使用同一版 Three 和同一 WebGL 上下文。
window.Campus3D = {T, OrbitControls};
