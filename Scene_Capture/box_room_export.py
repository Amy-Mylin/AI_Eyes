"""读取本扫描器导出的 SH0 球形高斯，按核实过的回接关系组合分段。"""
import json
import os
from pathlib import Path

import numpy as np
from box_merge_surfaces import merge_surfaces


def write_gaussians(rows,path):
    """将扫描器的中心、球形尺度和BGR颜色保存为标准SH0高斯PLY。"""
    count=len(rows)
    if not count:return
    labels='x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split()
    rgb=(rows[:,[6,5,4]]/255-.5)/.2820947918
    values=np.column_stack((rows[:,:3],rgb,np.full(count,np.log(4)),np.repeat(np.log(rows[:,3:4]),3,axis=1),np.ones(count),np.zeros((count,3)))).astype('<f4')
    temporary=Path(str(path)+'.tmp')
    with temporary.open('wb') as stream:
        stream.write(('ply\nformat binary_little_endian 1.0\ncomment SH degree: 0\nelement vertex '+str(count)+'\n'+''.join('property float '+name+'\n' for name in labels)+'end_header\n').encode())
        values.tofile(stream)
    os.replace(temporary,path)


def read_gaussians(path):
    with Path(path).open("rb") as stream:
        lines = []
        for _ in range(30):
            line = stream.readline(160)
            if line == b"end_header\n":
                break
            lines.append(line.strip())
        else:
            raise ValueError(f"无法读取高斯 PLY 文件头 {path}")
        names = [s.split()[-1] for s in lines if s.startswith(b"property float ")]
        expected = b"x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
        if b"format binary_little_endian 1.0" not in lines or names != expected:
            raise ValueError(f"高斯 PLY 格式与本扫描器不匹配 {path}")
        count = int(next(s.split()[-1] for s in lines if s.startswith(b"element vertex ")))
        values = np.fromfile(stream, dtype="<f4").reshape(count, len(expected))
    return values


def assemble(root, links, epochs):
    """返回属于当前房间坐标系的分段，未确认的分段留在原文件。"""
    parts = []
    for epoch in sorted(epochs):
        transform = np.eye(4)
        parent = epoch
        while str(parent) in links:
            entry = links[str(parent)]
            if entry["parent"] >= parent:
                raise ValueError("回接关系必须指向较早的分段")
            transform = np.asarray(entry["T_parent_epoch"]) @ transform
            parent = entry["parent"]
        if parent == root:
            parts.append((epoch, transform))
    return parts


def render_samples(folder, view, limit=22000):
    """全景只读历史高斯的固定抽样，原始分段的渲染密度和颜色不变。"""
    if not view:
        return np.empty((0, 8), np.float32)
    samples = []
    for epoch, transform in view:
        path = folder / f"epoch-{epoch}.ply"
        if not path.is_file():
            continue
        values = read_gaussians(path)
        stride = max(1, int(np.ceil(len(values) * len(view) / limit)))
        sample = values[::stride]
        xyz = sample[:, :3] @ transform[:3, :3].T + transform[:3, 3]
        bgr = np.clip((sample[:, [5, 4, 3]] * .2820947918 + .5) * 255, 0, 255)
        samples.append(np.column_stack((xyz, np.exp(sample[:, 7]), bgr, np.ones(len(sample)))).astype(np.float32))
    return np.concatenate(samples) if samples else np.empty((0, 8), np.float32)


def save_joined_rooms(folder):
    manifest = folder / "room-links.json"
    if not manifest.exists():
        return []
    links = json.loads(manifest.read_text(encoding="utf8"))["links"]
    roots = sorted({v["parent"] for v in links.values()} - {int(e) for e in links})
    exports = []
    for root in roots:
        components = assemble(root, links, {root, *(int(e) for e in links)})
        files = [(folder / f"epoch-{e}.ply", transform) for e, transform in components]
        if len(files) < 2 or not all(path.is_file() for path, _ in files):
            continue
        with files[0][0].open("rb") as src:
            header = src.read(1024).split(b"end_header\n",1)[0].splitlines()
        name = f"joined-room-{root}.ply"
        tmp = folder / (name + ".tmp")
        parts=[]
        for path,transform in files:
            values=read_gaussians(path)
            if not np.allclose(values[:,7:10],values[:,7:8],atol=1e-6,rtol=0):
                raise ValueError("合并器只支持盒端导出的球形高斯")
            values[:,:3]=values[:,:3]@transform[:3,:3].T+transform[:3,3]
            parts.append(values)
        merged=merge_surfaces(parts)
        with tmp.open("wb") as dest:
            dest.write(b"\n".join(b"element vertex " + str(len(merged)).encode() if line.startswith(b"element vertex ")
                                  else line for line in header) + b"\nend_header\n")
            merged.tofile(dest)
        os.replace(tmp, folder / name)
        exports.append(name)
    return exports
