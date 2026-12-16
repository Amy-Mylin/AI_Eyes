// 同一帧的状态、三态点数据与RGB必须有一致的发布版本、epoch和原帧号。
export function sameFrame(status,responses){
  const frame=status.frame_id===null?'None':String(status.frame_id);
  return responses.every(r=>r.ok&&Number(r.headers.get('X-Version'))===status.version&&
    Number(r.headers.get('X-Epoch'))===status.epoch&&r.headers.get('X-Source-Frame')===frame);
}
