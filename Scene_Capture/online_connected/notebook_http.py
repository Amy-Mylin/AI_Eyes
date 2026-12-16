"""已保存路线的本机接口，供既有扫描页和独立离线复查共用。"""
from http import HTTPStatus
from pathlib import Path
import json
import gzip
import re
import shutil
from urllib.parse import urlsplit

from route_notebook import (RevisionConflict, catalog, edit, notes, reference_images,
                            saved_route, session_folder, source_point,photo_sources,label_summary,object_proposals)
from local_observations import list_assets,fragment_path


def json_response(handler, value, status=200, filename=None):
    payload=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    encodings=[s.strip().lower().split(';',1) for s in handler.headers.get('Accept-Encoding','').split(',')]
    compress=len(payload)>=2048 and any(v[0]=='gzip' and not (len(v)>1 and re.fullmatch(r'\s*q=0(?:\.0*)?\s*',v[1])) for v in encodings)
    if compress:payload=gzip.compress(payload,compresslevel=1,mtime=0)
    handler.send_response(status)
    handler.send_header('Content-Type','application/json; charset=utf-8')
    handler.send_header('Content-Length',str(len(payload)))
    handler.send_header('Cache-Control','no-store')
    handler.send_header('Vary','Accept-Encoding')
    if compress:handler.send_header('Content-Encoding','gzip')
    if filename:handler.send_header('Content-Disposition',f'attachment; filename="{filename}"')
    handler.end_headers()
    handler.wfile.write(payload)


def send_asset(handler, path, mime):
    with path.open('rb') as stream:
        handler.send_response(200)
        handler.send_header('Content-Type',mime)
        handler.send_header('Content-Length',str(path.stat().st_size))
        handler.end_headers()
        shutil.copyfileobj(stream,handler.wfile)


def send_movie(handler,path):
    size=path.stat().st_size;interval=handler.headers.get('Range')
    lo,hi=0,size-1
    if interval:
        m=re.fullmatch(r'bytes=(\d*)-(\d*)',interval.strip())
        if not m or not any(m.groups()):lo=size
        elif m[1]:
            lo=int(m[1]);hi=min(size-1,int(m[2])) if m[2] else size-1
        else:lo=max(0,size-int(m[2]))
        if not 0<=lo<=hi<size:
            handler.send_response(416);handler.send_header('Content-Range',f'bytes */{size}');handler.end_headers();return
    handler.send_response(206 if interval else 200);handler.send_header('Accept-Ranges','bytes')
    if interval:handler.send_header('Content-Range',f'bytes {lo}-{hi}/{size}')
    handler.send_header('Content-Type','video/webm');remaining=hi-lo+1
    handler.send_header('Content-Length',str(remaining));handler.end_headers()
    with path.open('rb') as stream:
        stream.seek(lo)
        while remaining:
            packet=stream.read(min(128*1024,remaining))
            if not packet:break
            handler.wfile.write(packet);remaining-=len(packet)


def gap_movie(folder,route):
    base=folder/'route_review/gap_clips';path=base/'latest.json'
    if not path.is_file():return None
    item=json.loads(path.read_text())
    if (item.get('session')!=folder.name or item.get('map_version')!=route['map_version'] or item.get('supplement_version')!=route['supplement_version']
        or not re.fullmatch('[a-f0-9]{16}',item['key']) or not (base/item['key']/'source.webm').is_file()):return None
    return dict(url='gap-video/'+item['key']+'.webm',interval_s=item['interval_s'],source_frames=len(item['frames']),
                duration_s=item['duration_s'],image_evidence_only=True)


def dispatch(handler, root, *, list_records=None,resolve_record=None):
    path=urlsplit(handler.path).path
    if not path.startswith('/notebook/'):
        return False
    parts=path.strip('/').split('/')
    try:
        if handler.command=='GET' and parts==['notebook','catalog']:
            json_response(handler,list_records() if list_records else catalog(root))
            return True
        if len(parts)<3:raise ValueError('缺少扫描编号或操作')
        folder=resolve_record(parts[1]) if resolve_record else session_folder(root,parts[1])
        operation='/'.join(parts[2:])
        if handler.command=='POST' and operation in ('annotations','point'):
            origin=handler.headers.get('Origin')
            if origin and urlsplit(origin).netloc!=handler.headers.get('Host'):
                raise ValueError('编辑来源与本地查看页不符')
            length=int(handler.headers.get('Content-Length','0'))
            if handler.headers.get_content_type()!='application/json' or not 0<length<=8192:
                raise ValueError('标注格式或长度无效')
            body=json.loads(handler.rfile.read(length))
            if not isinstance(body,dict):raise ValueError('标注格式无效')
            if operation=='point':
                route=saved_route(folder,read_only=True)
                if body.get('map_version')!=route['map_version']:raise RevisionConflict('地图已更新，请重新打开')
                json_response(handler,source_point(folder,route,body.get('frame'),body.get('pixel')))
            else:json_response(handler,edit(folder,body))
        elif handler.command!='GET':
            handler.send_error(HTTPStatus.METHOD_NOT_ALLOWED)
        elif operation in ('package','export'):
            route=saved_route(folder,read_only=True)
            photos=reference_images(folder,route);returns=[]
            event_file=folder/'return-events.jsonl'
            if event_file.is_file():
                episodes={}
                for raw in event_file.read_text().splitlines():
                    e=json.loads(raw);idx=int(e['episode'])
                    episodes[idx]={'frame':e['reference_frame'],'elapsed_s':e['first_lost_stamp_s']-route['start_stamp_s'],
                        'reference_age_s':e['first_lost_stamp_s']-e['reference_stamp_s'],'image':f'return/{idx}.jpg',
                        'status':e['phase'],'origin':'当时已定位的实拍参考'}
                returns=list(episodes.values())
            else:
                for gap in route['gaps']:
                    if gap['end_s']-gap['start_s']<1:continue
                    prior=[p for p in photos if p['elapsed_s']<=gap['start_s']]
                    if prior:
                        ref=prior[-1];returns.append(dict(frame=ref['frame'],elapsed_s=gap['start_s'],
                             reference_age_s=gap['start_s']-ref['elapsed_s'],image=f"photo/{ref['frame']}.png",
                             origin='采后查到的上一张已存实拍'))
            package={'route':route,'annotations':notes(folder,route),'returns':returns,'gap_movie':gap_movie(folder,route),
                     'object_proposals':object_proposals(folder,route),
                     'photos':photos,
                     'surface':(folder/'surface.ply').is_file(),'pointcloud':(folder/'final.ply').is_file(),
                     'texture':next((s for s in ('textured-coverage.glb','textured.glb') if (folder/s).is_file()),None),
                     'gaussian':(folder/'route_review/gaussian/model.json').is_file() and (folder/'route_review/gaussian/scene.ply').is_file(),
                     'local_sections':list_assets(folder)}
            json_response(handler,package,filename=folder.name+'-route.json' if operation=='export' else None)
        elif operation in ('surface.ply','final.ply','textured.glb','textured-coverage.glb'):
            send_asset(handler,folder/operation,'application/octet-stream')
        elif operation=='labels':
            route=saved_route(folder,read_only=True);json_response(handler,label_summary(route,notes(folder,route)))
        elif re.fullmatch(r'gap-video/[0-9a-f]{16}\.webm',operation):
            movie=gap_movie(folder,saved_route(folder,read_only=True))
            if not movie or movie['url']!=operation:raise ValueError('该录像不属于当前复查版本')
            send_movie(handler,folder/'route_review/gap_clips'/parts[3][:-5]/'source.webm')
        elif operation in ('gaussian-info','gaussian.ply') or re.fullmatch(r'gaussian-photo/[0-9]+\.jpg',operation):
            base=folder/'route_review'/'gaussian';info=json.loads((base/'model.json').read_text(encoding='utf8'))
            if info['source']!=folder.name or info['original_map_version']!=saved_route(folder,read_only=True)['map_version']:
                raise ValueError('高斯展示与所选扫描记录的版本不符')
            if operation=='gaussian-info':json_response(handler,info)
            elif operation=='gaussian.ply':send_asset(handler,base/'scene.ply','application/octet-stream')
            else:
                frame=int(parts[3][:-4])
                if frame not in {v['frame'] for v in info['views']}:raise ValueError('未提供这个高斯视角')
                send_asset(handler,base/(str(frame)+'.jpg'),'image/jpeg')
        elif fragment_path(folder,operation):
            send_asset(handler,fragment_path(folder,operation),'application/octet-stream')
        elif re.fullmatch(r'return/[1-9][0-9]*\.jpg',operation):
            index=int(parts[3][:-4]);send_asset(handler,folder/f'return-{index}.jpg','image/jpeg')
        elif re.fullmatch(r'photo/[0-9]+\.png',operation):
            number=int(parts[3][:-4])
            images=photo_sources(folder,saved_route(folder,read_only=True))
            if number not in images:
                raise ValueError('该照片缺少有效机位或深度')
            send_asset(handler,images[number][0]/'native'/'detail-frames'/f'{number}-rgb.png','image/png')
        else:handler.send_error(HTTPStatus.NOT_FOUND)
    except RevisionConflict as error:
        json_response(handler,{'error':str(error)},409)
    except (BrokenPipeError,ConnectionResetError):
        pass
    except FileNotFoundError:
        json_response(handler,{'error':'这份扫描的源文件尚未就绪'},404)
    except (ValueError,KeyError,TypeError) as error:
        json_response(handler,{'error':str(error)},400)
    return True
