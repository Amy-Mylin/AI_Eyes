import { FRAME_TIMEOUT_MS, PERCEPTION_MAX_AGE_MS } from './protocol.ts';
import type { Snapshot } from './protocol.ts';

// 浏览器和服务默认同机 UTC；时钟或传输不可核对时保守撤销。
export function perceptionFresh(state: Snapshot, now: number, connected: boolean): boolean {
  const frame = state.frame;
  const result = state.perception;
  if (!connected || !frame || !result || frame.frameId !== result.frameId
    || frame.sourceId !== result.sourceId) return false;
  if (!sourceClockTrusted(state, now, connected, result.receivedAt)) return false;
  const frameAge = now - Date.parse(frame.at);
  if (frameAge < 0 || frameAge >= FRAME_TIMEOUT_MS) return false;
  const deadline = result.validUntil
    ? Date.parse(result.validUntil)
    : Math.min(Date.parse(result.at), Date.parse(result.receivedAt)) + PERCEPTION_MAX_AGE_MS;
  return Number.isFinite(deadline) && now < deadline;
}

export function sourceClockTrusted(
  state: Snapshot, now: number, connected: boolean, receivedAt: string,
): boolean {
  if (!connected) return false;
  const serverAge = now - Date.parse(state.serverAt);
  return Number.isFinite(serverAge) && serverAge >= 0 && serverAge <= 1_000
    && now >= Date.parse(receivedAt);
}
